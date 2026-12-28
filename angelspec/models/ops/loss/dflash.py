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

"""DFlash loss and metric operations shared by full and chunked projections."""

import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_VALID_DFLASH_LOSS_OBJECTIVES = {"decay", "dpace"}


def _dflash_loss_chunk() -> int:
    """Row budget for chunked draft-logit projection (0/unset => no chunking).

    Without checkpointing only decay without distillation can be chunked.
    Checkpointed chunks also support D-PACE and distillation, but not subclass
    loss hooks. See ``DFlashLossMixin._compute_loss`` for the routing rules.
    """
    return int(os.environ.get("ANGELSPEC_DFLASH_LOSS_CHUNK", "0") or 0)


def _dflash_e2e_tv_vocab_chunk() -> int:
    """Vocab-dim chunk size for the e2e-TV loss streaming softmax+min.

    Controls the peak-memory / kernel-launch trade-off inside
    ``_compute_e2e_tv_loss``. ``0`` / unset => fall back to the module default
    (8192). Smaller values reduce peak GPU memory (useful for large vocab or
    long sequences that trigger OOM) at the cost of more kernel launches.
    """
    return int(os.environ.get("ANGELSPEC_DFLASH_E2E_TV_VOCAB_CHUNK", "0") or 0)


# Default vocab-dim chunk size when neither the env var nor the call-site
# override is set. Chosen to keep per-chunk fp32 tensors small while
# amortizing kernel-launch overhead on typical (B*nb*γ, V~150k) shapes.
_DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT = 8192


def _dpace_position_weights(confidences: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute detached D-PACE weights from per-position draft confidences."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"dflash_dpace_alpha must be in [0, 1], got {alpha}")

    with torch.no_grad():
        smoothed = (1.0 - alpha) * confidences.float() + alpha
        prefix_products = torch.cumprod(smoothed, dim=-1)
        weights = torch.flip(
            torch.cumsum(torch.flip(prefix_products, dims=[-1]), dim=-1),
            dims=[-1],
        )
        return weights.to(dtype=confidences.dtype)


def _hc_topk_hits(
    candidates: torch.Tensor, label_ids: torch.Tensor, binary_mask: torch.Tensor
) -> torch.Tensor:
    """Per-slot masked count of positions whose label is among their top-k candidate ids.

    The numerator of ``hc_topk_recall``: ``binary_mask`` is ``[..., block_size]``,
    ``candidates`` ``[..., k]`` in the same flattened position order as ``label_ids``.
    Returns ``[block_size]``.
    """
    hits = (candidates.reshape(label_ids.numel(), -1) == label_ids.reshape(-1, 1)).any(dim=-1)
    masked = hits.view(binary_mask.shape).float() * binary_mask.float()
    return masked.reshape(-1, binary_mask.shape[-1]).sum(dim=0)


@torch.no_grad()
def _accept_rates(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row speculative-sampling acceptance at ``temperature``, ``q`` and ``p`` the softmax
    of ``student_logits / temperature`` and of ``teacher_logits / temperature`` (``[R, V]``):

    - the drafter samples its token from ``q``: ``sum_v min(p_v, q_v)``;
    - the drafter proposes ``draft_ids`` (``[R]``, its argmax), its distribution then being
      one-hot in the ratio test: ``p`` of that token.

    Returns both, ``[R]`` each, in float32.
    """
    sampled, proposed = [], []
    for start in range(0, student_logits.size(0), 512):
        rows = slice(start, start + 512)
        q = torch.softmax(student_logits[rows].float() / temperature, dim=-1)
        p = torch.softmax(teacher_logits[rows].float() / temperature, dim=-1)
        proposed.append(p.gather(-1, draft_ids[rows].unsqueeze(-1)).squeeze(-1))
        sampled.append(torch.minimum(p, q, out=p).sum(dim=-1))
    return torch.cat(sampled), torch.cat(proposed)


def dflash_weight_mask(
    block_keep_mask: torch.Tensor,
    valid_label_mask: torch.Tensor,
    safe_label_indices: torch.Tensor,
    loss_mask: torch.Tensor,
    first_pred_slot: int,
) -> torch.Tensor:
    """Supervised slots before objective weighting, also used for accuracy."""
    _, n_blocks, block_size = valid_label_mask.shape
    mask = block_keep_mask.unsqueeze(-1).expand(-1, -1, block_size).float()
    mask = mask * valid_label_mask.float()
    slots = torch.arange(block_size, device=valid_label_mask.device).view(1, 1, -1)
    mask = mask * (slots >= first_pred_slot).float()
    return mask * torch.gather(
        loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
    )


def decay_weights(
    mask: torch.Tensor, first_pred_slot: int, gamma: Optional[float]
) -> torch.Tensor:
    if gamma is not None and gamma > 0:
        slots = torch.arange(mask.shape[-1], device=mask.device).view(1, 1, -1)
        return mask * torch.exp(-(slots - first_pred_slot).clamp(min=0).float() / gamma)
    return mask


def dpace_weights(
    mask: torch.Tensor, ce: torch.Tensor, first_pred_slot: int, alpha: float
) -> torch.Tensor:
    """Apply continuation weights to prediction slots only, detaching confidences."""
    with torch.no_grad():
        weights = torch.ones_like(mask)
        if mask.shape[-1] > first_pred_slot:
            confidences = torch.exp(-ce[..., first_pred_slot:].float())
            weights[..., first_pred_slot:] = _dpace_position_weights(confidences, alpha)
    return mask * weights


def e2e_tv_loss(
    student_logits_pb: torch.Tensor,
    teacher_logits_pb: torch.Tensor,
    valid_mask_pb: torch.Tensor,
    vocab_chunk: Optional[int] = None,
    *,
    sp_size: int = 1,
    sp_group=None,
):
    """End-to-end multi-step TV loss (γ-step accepted-length objective)::

        α_i     = 1 - TV(p_i, q_i) = Σ_v min(p_i,v, q_i,v)  ∈ (0, 1]
        L_e2e   = 1 - (1/γ) * Σ_{j=1..γ}  Π_{i=1..j} α_i

    γ = block_size. The prefix product couples steps inside a block, giving
    intrinsic per-step weighting, so this term ignores decay / flat_weights.
    Inputs are ``[B, n_blocks, block_size, V]`` logits and a
    ``[B, n_blocks, block_size]`` validity mask (T=1). Returns
    ``(loss, detached_mean_accept_length)``.

    Under USP the loss divides by the SP-global valid-block count (the same
    contract the CE term follows), so the later gradient SUM reconstructs the
    full-sequence mean. ``accept_length`` stays on the local count to match how
    the trainer reduces logged components.

    ``vocab_chunk`` controls the streaming-softmax chunk size along the
    vocab dimension (see the memory-optimized implementation below).
    ``None`` (default) resolves in order:
      1. ``ANGELSPEC_DFLASH_E2E_TV_VOCAB_CHUNK`` env var, if set to > 0.
      2. Module default ``_DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT`` (8192).
    Smaller values reduce peak GPU memory at the cost of more kernel
    launches; useful when large-V + long-seq training OOMs here.
    """
    # fp32 for the O(V) min-sum and the chain of up-to-γ products.
    # Memory-optimized: compute α = Σ_v min(softmax(t), softmax(s)) in a
    # vocab-chunked streaming manner so at most one chunk's fp32 tensor is
    # materialized at a time (peak memory ≈ chunk_size fp32 slices instead
    # of a full fp32 softmax over the vocab dimension). ``t_lse`` / ``s_lse``
    # are the log-sum-exp normalizers, so each softmax slice is computed as
    # ``exp(logits_slice - lse)`` without ever forming the full-vocab
    # softmax. Gradient flows through the student branch of min.

    # Teacher lse: cast to fp32 for the reduction, drop the fp32 copy.
    _t_logits_f32_tmp = teacher_logits_pb.float()
    t_lse = torch.logsumexp(_t_logits_f32_tmp, dim=-1, keepdim=True)  # [B, nb, γ, 1]
    del _t_logits_f32_tmp

    # Resolve chunk size: explicit arg > env var > module default.
    if vocab_chunk is None or vocab_chunk <= 0:
        env_chunk = _dflash_e2e_tv_vocab_chunk()
        vocab_chunk = env_chunk if env_chunk > 0 else _DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT

    # Compute α = Σ_v min(softmax(t), softmax(s)) via vocab-chunked
    # streaming. Materializes at most one chunk's fp32 tensor at a time.
    s_logits_f32 = student_logits_pb.float()
    s_lse = torch.logsumexp(s_logits_f32, dim=-1, keepdim=True)  # [B, nb, γ, 1]
    vocab_size_local = teacher_logits_pb.size(-1)
    alpha = torch.zeros(
        s_logits_f32.shape[:-1], dtype=torch.float32, device=s_logits_f32.device
    )  # [B, nb, γ]
    for start_ in range(0, vocab_size_local, vocab_chunk):
        end_ = min(start_ + vocab_chunk, vocab_size_local)
        # softmax slices via exp(logits - lse); grad flows through s.
        t_slice = torch.exp(teacher_logits_pb[..., start_:end_].float() - t_lse)
        s_slice = torch.exp(s_logits_f32[..., start_:end_] - s_lse)
        alpha = alpha + torch.minimum(t_slice, s_slice).sum(dim=-1)
        del t_slice, s_slice
    # α ∈ (0, 1]; gradient flows through the student branch of min.

    # Set α:=1 on invalid slots so cumprod treats them as identity.
    m = valid_mask_pb.float()
    alpha_effective = alpha * m + (1.0 - m)
    prefix_prod = torch.cumprod(alpha_effective, dim=-1)  # [B, nb, γ]

    gamma_valid = m.sum(dim=-1).clamp(min=1.0)  # [B, nb]
    accept_length_pb = (prefix_prod * m).sum(dim=-1)  # [B, nb]
    e2e_per_block = 1.0 - accept_length_pb / gamma_valid

    block_has_valid = (m.sum(dim=-1) > 0).float()
    local_denom = block_has_valid.sum().clamp(min=1.0)

    # Same global-count contract as the CE term: divide the LOCAL numerator by
    # the SP-GLOBAL valid-block count so the gradient SUM over SP reconstructs
    # the full-sequence mean. Dividing by the local count inflates the term by
    # ~sp_size, and because the per-rank valid-block counts differ (anchors are
    # strided, then masked by bounds / loss_mask), it also reweights each block
    # by N_global/N_local on top of that — a per-step distortion, not a constant.
    # Unconditional within this branch: every rank enters it together (the
    # weight and last_hidden_states are batch-uniform), so the scalar
    # all-reduce stays symmetric and cannot deadlock.
    if sp_size > 1:
        global_blocks = block_has_valid.sum().detach().clone()
        dist.all_reduce(global_blocks, op=dist.ReduceOp.SUM, group=sp_group)
        loss_denom = global_blocks.clamp(min=1.0)
    else:
        loss_denom = local_denom
    e2e_tv_loss = (e2e_per_block * block_has_valid).sum() / loss_denom

    with torch.no_grad():
        # The metric keeps the LOCAL denominator: the trainer reduces logged
        # components with a plain mean over ranks, which reads a local mean
        # correctly but would show a global-count fraction at 1/sp_size.
        accept_length = (accept_length_pb * block_has_valid).sum() / local_denom

    return e2e_tv_loss, accept_length.detach()


def selector_training_candidates(
    candidate_ids: torch.Tensor,  # [..., top_k]
    target_ids: torch.Tensor,  # [...]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the K-way selector label set, injecting a missing target at rank K.

    The unary top-k is what the selector reranks at serving time, so training
    scores exactly that set. When the hard target falls outside it there is no
    valid K-way label, so the weakest candidate is replaced by the target; every
    position then has a well-defined label without growing the selector to the
    full vocabulary.

    Returns ``(training_candidate_ids, target_positions, contains_target)``.
    ``contains_target`` marks the positions whose target was already in the
    original unary top-k — i.e. the ones the selector could actually recover at
    serving time — so metrics can exclude the injected ones.
    """
    top_k = candidate_ids.shape[-1]
    target_matches = candidate_ids.eq(target_ids.unsqueeze(-1))
    contains_target = target_matches.any(dim=-1)
    target_positions = target_matches.to(torch.int64).argmax(dim=-1)
    target_positions = torch.where(contains_target, target_positions, top_k - 1)

    training_candidate_ids = candidate_ids.clone()
    training_candidate_ids[..., -1] = torch.where(
        contains_target, training_candidate_ids[..., -1], target_ids
    )
    return training_candidate_ids, target_positions, contains_target


def chunked_dflash_loss(
    model,
    hidden,
    targets,
    previous,
    keep,
    label_valid,
    label_indices,
    loss_mask,
    head,
    n_blocks,
    anchors,
    teacher,
    teacher_at_labels,
    target_norm,
    chunk,
    return_draft,
):
    batch, _, width = hidden.shape
    block = model.block_size
    per_chunk = max(1, chunk // max(1, batch * block))
    hidden_blocks = hidden.reshape(batch, n_blocks, block, width)
    first = model.first_pred_slot
    mask = dflash_weight_mask(keep, label_valid, label_indices, loss_mask, first)
    available = teacher is not None or teacher_at_labels is not None
    lk_active = model.lk_loss_weight > 0 and available
    kl_active = not lk_active and model.kl_loss_weight > 0 and available
    tv_active = model.e2e_tv_loss_weight > 0 and available
    want_teacher = lk_active or kl_active or tv_active
    if model.l1_loss_alpha > 0 and not available:
        raise ValueError("L1 distillation requires teacher hidden states")
    selector = model._path_selector() is not None and model.path_selector_loss_alpha != 0
    corpus_ce = model.ce_loss_alpha > 0 and not (lk_active or kl_active)

    def compute(h, target, prev, binary, teacher_h, weight, start):
        nb = h.shape[1]
        hflat = h.reshape(batch, nb * block, width)
        logits = model._compute_draft_logits(hflat, weight, prev, nb, block_start=start)
        candidates = model._hc_topk_candidates
        if model.fp32_lm_head:
            logits = logits.float()
        flat = logits.reshape(-1, logits.shape[-1])
        with torch.set_grad_enabled(torch.is_grad_enabled() and model.ce_loss_alpha != 0):
            ce = F.cross_entropy(flat, target.reshape(-1), reduction="none").reshape(
                batch, nb, block
            )
        objective = binary
        if model.loss_objective == "decay":
            objective = decay_weights(binary, first, model.loss_decay_gamma)
        elif model.loss_objective == "dpace":
            with torch.no_grad():
                objective = dpace_weights(binary, ce, first, model.dpace_alpha)
        teacher_logits = None
        if want_teacher or model.l1_loss_alpha > 0:
            with torch.no_grad():
                th = target_norm(teacher_h) if target_norm is not None else teacher_h
                teacher_logits = F.linear(th.to(weight.dtype), weight).reshape_as(flat)
        l1 = torch.zeros_like(ce)
        if model.l1_loss_alpha > 0:
            l1 = model._compute_l1_loss(flat, teacher_logits).reshape_as(ce)
        zero = flat.new_zeros(())
        base_num = ((model.ce_loss_alpha * ce + model.l1_loss_alpha * l1) * objective).sum()
        kl_num, lk_num, tv_num, accept_num, blocks = zero, zero, zero, zero, zero
        if lk_active:
            term = model._compute_lk_loss(flat, teacher_logits, model.lk_loss_type, model.lk_eta)
            lk_num = (term * objective.reshape(-1).float()).sum()
        elif kl_active:
            term = model._compute_topk_kl_loss_variant_b(flat, teacher_logits, model.kl_topk)
            kl_num = (term * objective.reshape(-1).float()).sum()
        if tv_active:
            blocks = (binary.sum(-1) > 0).float().sum()
            # Reduce across ranks once, after accumulating all local chunks.
            tv, accepted = e2e_tv_loss(
                logits.reshape(batch, nb, block, -1),
                teacher_logits.reshape(batch, nb, block, -1),
                binary,
                vocab_chunk=model.e2e_tv_vocab_chunk,
            )
            tv_num, accept_num = tv * blocks, accepted * blocks
        teacher_ids = teacher_logits.argmax(-1) if want_teacher else None
        hc_hits = (
            _hc_topk_hits(candidates, teacher_ids if teacher_ids is not None else target, binary)
            if candidates is not None
            else flat.new_zeros(block)
        )
        sel_num, recall, sel_correct, serving = zero, zero, zero, zero
        if selector:
            labels = target.reshape(batch, -1)
            if model.path_selector_teacher_labels and not corpus_ce and teacher_ids is not None:
                labels = teacher_ids.reshape(batch, -1)
            sel_num, recall, sel_correct, serving = model._path_selector_sums(
                unary_logits=logits,
                hidden=hflat,
                prev_token_ids=prev.reshape(batch, -1),
                label_ids=labels,
                objective_weights=(
                    objective if model.path_selector_objective_weighting else binary
                ).reshape(batch, -1),
                binary_mask=binary.reshape(batch, -1),
            )
        with torch.no_grad():
            predicted = model._greedy_draft_ids(logits, hflat, prev.reshape(batch, -1)).reshape_as(
                target
            )
            correct = ((predicted == target) & (binary > 0.5)).float().sum((0, 1))
            teacher_correct = (
                ((predicted == teacher_ids.reshape_as(target)) & (binary > 0.5))
                .float()
                .sum((0, 1))
                if teacher_ids is not None
                else torch.zeros_like(correct)
            )
            ce_num = (ce * objective).sum()
            l1_num = (l1 * objective.float()).sum()
            ce_position = (ce * binary).sum((0, 1))
            proposals = flat.argmax(-1).reshape_as(target) if return_draft else target.new_empty(0)
        return (
            base_num,
            kl_num,
            lk_num,
            tv_num,
            sel_num,
            objective.sum(),
            binary.sum(),
            blocks,
            ce_num,
            l1_num,
            accept_num,
            recall.detach(),
            sel_correct.detach(),
            serving.detach(),
            hc_hits,
            correct,
            teacher_correct,
            ce_position,
            binary.sum((0, 1)),
            proposals,
        )

    totals = None
    proposal_parts = []
    for start in range(0, n_blocks, per_chunk):
        end = min(start + per_chunk, n_blocks)
        th = None
        if want_teacher or model.l1_loss_alpha > 0:
            if teacher_at_labels is not None:
                th = teacher_at_labels.reshape(batch, n_blocks, block, -1)[:, start:end]
            else:
                indices = (label_indices[:, start:end] - 1).clamp(min=0).reshape(batch, -1)
                th = teacher.gather(1, indices.unsqueeze(-1).expand(-1, -1, teacher.shape[-1]))
                th = th.reshape(batch, end - start, block, -1)
        args = (
            hidden_blocks[:, start:end],
            targets[:, start:end],
            previous[:, start:end],
            mask[:, start:end],
            th,
            head,
            start,
        )
        if torch.is_grad_enabled():
            values = checkpoint(compute, *args, use_reentrant=False)
        else:
            values = compute(*args)
        totals = (
            list(values[:-1]) if totals is None else [a + b for a, b in zip(totals, values[:-1])]
        )
        if return_draft:
            proposal_parts.append(values[-1])
    if totals is None:
        raise ValueError("Chunked loss requires at least one block")
    (
        base,
        kl,
        lk,
        tv,
        sel,
        weighted,
        binary,
        blocks,
        ce,
        l1,
        accepted,
        recall,
        sel_correct,
        serving,
        hc_hits,
        correct,
        teacher_correct,
        ce_pos,
        count_pos,
    ) = totals
    counts = torch.stack([weighted.detach(), binary.detach(), blocks.detach()])
    if model.sp_size > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=model.sp_group)
    denom = counts[0].clamp(min=1e-6)
    base, kl, lk = (
        base / denom,
        (kl / denom.float()).to(base.dtype),
        (lk / denom.float()).to(base.dtype),
    )
    loss = base
    if lk_active or kl_active:
        mix = max(0.0, min(1.0, model.lk_loss_weight if lk_active else model.kl_loss_weight))
        loss = mix * (lk if lk_active else kl) + (1 - mix) * base
    tv = tv / counts[2].clamp(min=1)
    loss = loss + model.e2e_tv_loss_weight * tv
    components = {
        "ce_loss": (ce / weighted.clamp(min=1e-6)).detach(),
        "kl_loss": kl.detach(),
        "lk_loss": lk.detach(),
        "e2e_tv_loss": tv.detach(),
    }
    if model.l1_loss_alpha > 0:
        components["l1_loss"] = (l1 / weighted.clamp(min=1e-6)).detach()
    if want_teacher:
        components["teacher_acc_per_position"] = teacher_correct / count_pos.clamp(min=1)
    if tv_active:
        components["e2e_accept_len"] = (accepted / blocks.clamp(min=1)).detach()
    if model.hidden_correction_topk:
        components["hc_topk_recall"] = (hc_hits.sum() / binary.clamp(min=1e-6)).detach()
        components["hc_topk_recall_per_position"] = (hc_hits / count_pos.clamp(min=1)).detach()
    if selector:
        selector_loss = sel / (
            denom if model.path_selector_objective_weighting else counts[1].clamp(min=1e-6)
        )
        loss = loss + model.path_selector_loss_alpha * selector_loss
        components.update(
            selector_loss=selector_loss.detach(),
            selector_recall=(recall / binary.clamp(min=1e-6)).detach(),
            selector_acc=(sel_correct / serving.clamp(min=1e-6)).detach(),
        )
    if model.gate_entropy_weight > 0 and hasattr(model.draft_model, "gate_entropy"):
        loss = loss + model.gate_entropy_weight * model.draft_model.gate_entropy()
    if model.sp_size > 1:
        loss = loss + hidden.sum() * 0
    result = (
        loss,
        correct.sum() / binary.clamp(min=1),
        ce_pos / count_pos.clamp(min=1),
        correct / count_pos.clamp(min=1),
        count_pos,
        components,
    )
    if return_draft:
        return (
            *result,
            {
                "draft_hidden": hidden,
                "proposals": torch.cat(proposal_parts, dim=1),
                "anchor_positions": anchors,
                "block_keep_mask": keep,
            },
        )
    return result
