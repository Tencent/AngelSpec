# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""MTP supervision over valid rows, including chunked projection and recomputation."""

import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from angelspec.models.ops.loss.distillation import (
    _ce_from_logits,
    _compiled_ce_from_logits,
    _kl_full,
    _kl_topk_variant_a,
    _kl_variant_b,
    lk_tv_kl_per_pos,
)


def mtp_loss_chunk_rows() -> int:
    """Rows projected to the full vocabulary at once in the MTP losses.

    ANGELSPEC_MTP_LOSS_CHUNK overrides it; 0 disables chunking. Small chunks are slow
    (per-chunk overhead dominates below ~1024 rows) without lowering peak memory
    further; 4096 runs at the unchunked speed.
    """
    return int(os.environ.get("ANGELSPEC_MTP_LOSS_CHUNK", "4096") or 0)


def mtp_loss_from_hs(
    post_norm_hidden_flat: torch.Tensor,
    target_hidden_states_flat: torch.Tensor,
    valid_idx: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_lm_head_weight: torch.Tensor,
    *,
    use_kl: bool = False,
    kl_topk=None,
    kl_variant: str = "a",
    gt_labels_flat: torch.Tensor = None,
    ce_use_ground_truth: bool = False,
    single_step_form: str = None,
    single_step_eta: float = 3.0,
    return_per_pos: bool = False,
    ce_requires_grad: bool = True,
    checkpoint_chunks: bool = False,
    metric_source_ids: torch.Tensor = None,
    metric_num_sources: int = 0,
):
    """CE + (optional) KL loss for the single-head MTP draft.

    The draft hidden states are ALREADY post-final_layernorm (the MTP backbone
    applies final_layernorm), so we project them straight through the tied
    lm_head — no extra RMSNorm here (unlike the Eagle3 fused path).

    Args:
        post_norm_hidden_flat: (B*T, H) draft hidden states after final_layernorm.
        target_hidden_states_flat: (B*T, H_t) target last hidden states.
        valid_idx: (N,) indices of non-masked positions.
        lm_head_weight: (V, H) tied/frozen student head (== target head).
        target_lm_head_weight: (V, H_t) frozen target head (teacher).
        use_kl: whether to compute the KL term.
        kl_topk: teacher top-k subspace size (None = full vocab).
        kl_variant: "a" (subspace renorm) or "b" (full softmax, top-k accumulate).
        gt_labels_flat: (B*T,) ground-truth next-token ids (data hard labels).
            Required when ce_use_ground_truth=True.
        ce_use_ground_truth: when True the CE target is the data's ground-truth
            token instead of the target model's own argmax (self-distillation,
            whose train-time acc is an over-optimistic proxy for serve acceptance).
            KL teacher is always the target head.
        single_step_form: when set ("tv"/"kl"/"lk") the ``kl_sum`` slot carries this
            single-step distillation term (via ``lk_tv_kl_per_pos``) instead of the
            plain forward-KL; ``use_kl`` is ignored.
        single_step_eta: LK schedule decay rate (form="lk" only).
        return_per_pos: also return per-position ``ell`` and ``alpha`` (= 1 − TV) on
            the full flat grid (``post_norm_hidden_flat.shape[0]``); requires
            ``single_step_form``.

    Returns:
        (ce_sum, kl_sum, correct, count, correct_gt) — all sum-reduced over valid
        positions; the caller divides by ``count`` to recover the mean (keep this
        sum-then-divide path to avoid a sum/mean gradient-scale pitfall).
        ``correct`` = draft argmax == target argmax (self-distill acc);
        ``correct_gt`` = draft argmax == ground-truth token (real-acceptance proxy).
        With ``return_per_pos`` two extra tensors (ell_full, alpha_full), each [B*T],
        are appended (non-valid positions filled ell=0 / alpha=1).
    """
    hs_all = post_norm_hidden_flat.index_select(0, valid_idx)
    ths_all = target_hidden_states_flat.index_select(0, valid_idx)
    gt_all = gt_labels_flat.index_select(0, valid_idx) if gt_labels_flat is not None else None
    source_all = None
    source_totals = None
    if metric_source_ids is not None:
        if metric_num_sources < 1 or metric_source_ids.shape != (post_norm_hidden_flat.shape[0],):
            raise ValueError("Invalid MTP source metric shape or source count")
        source_all = metric_source_ids.index_select(0, valid_idx)
        source_totals = torch.zeros(
            (metric_num_sources, 3), dtype=torch.int64, device=hs_all.device
        )

    if ce_use_ground_truth and gt_all is None:
        raise ValueError("ce_use_ground_truth=True requires gt_labels_flat")
    if return_per_pos and single_step_form is None:
        raise ValueError("return_per_pos=True requires single_step_form")

    # Chunk over valid rows so the full-vocab logits [N, V] never materialise at
    # once (at 128k a 32k-row shard × 120832 vocab is ~15 GB fp32 and OOMs). All
    # returned quantities are position-wise sums, so summing per chunk is exact.
    n = hs_all.shape[0]
    chunk = mtp_loss_chunk_rows()
    if chunk <= 0 or chunk >= n:
        chunk = n if n > 0 else 1

    ce_sum = hs_all.new_zeros(())
    kl_sum = hs_all.new_zeros(())
    correct_sum = hs_all.new_zeros((), dtype=torch.float32)
    correct_gt_sum = hs_all.new_zeros((), dtype=torch.float32)
    count = torch.tensor(float(n), device=hs_all.device)

    # Per-position ell/alpha on the valid subset; scattered to the full grid below.
    ell_valid = hs_all.new_zeros(n) if return_per_pos else None
    alpha_valid = hs_all.new_zeros(n) if return_per_pos else None

    def loss_chunk(hs, ths, student_weight, teacher_weight, gt_tokens, source_ids=None):
        target_logits = F.linear(ths, teacher_weight)
        target_tokens = target_logits.argmax(-1)
        student_logits = F.linear(hs, student_weight)
        student_tokens = student_logits.argmax(-1)
        ce_target_tokens = gt_tokens if ce_use_ground_truth else target_tokens
        if torch.is_grad_enabled() and ce_requires_grad:
            ce_tok = _ce_from_logits(student_logits, ce_target_tokens)
        else:
            with torch.no_grad():
                ce = _compiled_ce_from_logits if student_logits.is_cuda else _ce_from_logits
                ce_tok = ce(student_logits, ce_target_tokens)
        hits = student_tokens == target_tokens
        hits_gt = student_tokens == gt_tokens if gt_tokens is not None else None
        correct = hits.float().sum()
        correct_gt = hits_gt.float().sum() if hits_gt is not None else correct.new_zeros(())
        ell = hs.new_zeros(hs.shape[0])
        alpha = hs.new_ones(hs.shape[0])
        if single_step_form is not None:
            ell, tv = lk_tv_kl_per_pos(
                student_logits,
                target_logits,
                single_step_form,
                eta=single_step_eta,
                topk=kl_topk,
            )
            alpha = 1.0 - tv
        elif use_kl:
            if kl_topk is None:
                ell = _kl_full(student_logits, target_logits)
            elif kl_variant == "b":
                ell = _kl_variant_b(student_logits, target_logits, int(kl_topk))
            else:
                ell = _kl_topk_variant_a(student_logits, target_logits, int(kl_topk))
        values = ce_tok.sum(), ell.sum(), correct, correct_gt, ell, alpha
        if source_ids is not None:
            from angelspec.utils.source_metrics import grouped_acceptance

            source_counts = grouped_acceptance(
                source_ids,
                hits,
                (
                    hits_gt
                    if hits_gt is not None
                    else torch.zeros_like(student_tokens, dtype=torch.bool)
                ),
                metric_num_sources,
            )
            return (*values, source_counts)
        return values

    use_checkpoint = (
        checkpoint_chunks
        and torch.is_grad_enabled()
        and any(
            tensor.requires_grad
            for tensor in (
                hs_all,
                ths_all,
                lm_head_weight,
                target_lm_head_weight,
            )
        )
    )
    for start in range(0, n, chunk):
        arguments = (
            hs_all[start : start + chunk],
            ths_all[start : start + chunk],
            lm_head_weight,
            target_lm_head_weight,
            gt_all[start : start + chunk] if gt_all is not None else None,
        )
        if source_all is not None:
            arguments = (*arguments, source_all[start : start + chunk])
        if use_checkpoint:
            values = checkpoint(loss_chunk, *arguments, use_reentrant=False)
        else:
            values = loss_chunk(*arguments)
        if source_all is not None:
            source_totals = source_totals + values[-1]
            values = values[:-1]
        ce_part, kl_part, correct, correct_gt, ell, alpha = values
        ce_sum = ce_sum + ce_part
        kl_sum = kl_sum + kl_part
        correct_sum = correct_sum + correct
        correct_gt_sum = correct_gt_sum + correct_gt
        if return_per_pos:
            ell_valid[start : start + chunk] = ell
            alpha_valid[start : start + chunk] = alpha

    if return_per_pos:
        m = post_norm_hidden_flat.shape[0]
        ell_full = hs_all.new_zeros(m)
        alpha_full = hs_all.new_ones(m)
        ell_full = ell_full.index_copy(0, valid_idx, ell_valid)
        alpha_full = alpha_full.index_copy(0, valid_idx, alpha_valid)
        result = ce_sum, kl_sum, correct_sum, count, correct_gt_sum, ell_full, alpha_full
    else:
        result = ce_sum, kl_sum, correct_sum, count, correct_gt_sum
    return (*result, source_totals) if source_totals is not None else result
