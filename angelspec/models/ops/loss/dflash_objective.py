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

"""DFlash training objectives, projection routing and per-position metrics."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from angelspec.models.ops.loss.dflash import (
    _accept_rates,
    _dflash_loss_chunk,
    _hc_topk_hits,
    chunked_dflash_loss,
    decay_weights,
    dflash_weight_mask,
    dpace_weights,
    e2e_tv_loss,
    selector_training_candidates,
)
from angelspec.models.ops.loss.distillation import _kl_variant_b, lk_tv_kl_per_pos
from angelspec.utils.logging import logger


@dataclass(frozen=True)
class DFlashLossInputs:
    """One backbone pass and the supervision shared by all projection paths.

    Labels, predecessors and label indices are [batch, blocks, block_size].
    Teacher states are either a full sequence or pre-gathered rows under USP.
    """

    draft_hidden: torch.Tensor
    target_ids: torch.Tensor
    prev_token_ids: torch.Tensor
    block_keep_mask: torch.Tensor
    valid_label_mask: torch.Tensor
    safe_label_indices: torch.Tensor
    loss_mask: torch.Tensor
    lm_head_weight: torch.Tensor
    n_blocks: int
    anchor_positions: torch.Tensor
    last_hidden_states: Optional[torch.Tensor]
    teacher_hidden_at_labels: Optional[torch.Tensor]
    target_norm: Optional[nn.Module]

    @property
    def teacher_available(self) -> bool:
        return self.last_hidden_states is not None or self.teacher_hidden_at_labels is not None


class DFlashLossMixin:
    """Loss hooks on the training wrapper; all parameters stay on the drafter."""

    @staticmethod
    def _compute_l1_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """L1 distribution-distillation loss (DSpark ``l1_per_token``).

        Per-position L1 distance ``Σ_i |softmax(student)_i - softmax(teacher)_i|``
        between the full-vocab next-token distributions, which equals ``2·TV``.
        Returns [N].
        """
        tv, _ = lk_tv_kl_per_pos(student_logits, teacher_logits, form="tv")
        return 2.0 * tv

    def _compute_topk_kl_loss_variant_b(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        topk: int = 10,
    ) -> torch.Tensor:
        """Top-K KL divergence (Variant B) for DFlash distillation. Returns [N]."""
        return _kl_variant_b(student_logits, teacher_logits, topk)

    def _compute_lk_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        loss_type: str = "hybrid",
        eta: float = 3.0,
    ) -> torch.Tensor:
        """LK (acceptance-rate) distillation loss for DFlash.

          * ``loss_type="alpha"``  →  -log( sum_i min(p_i, q_i) )
          * ``loss_type="hybrid"`` →  lambda*KL(p||q) + (1-lambda)*TV(p, q),
                lambda = exp(-eta * sg[alpha]), alpha = sum_i min(p_i, q_i).

        ``p`` = teacher (detached), ``q`` = student, both full-vocab. Returns [N]
        per-position LK loss.
        """
        if loss_type == "alpha":
            # alpha = Σ_i min(p_i, q_i) == 1 − TV(p, q); reuse the shared TV term.
            tv, _ = lk_tv_kl_per_pos(student_logits, teacher_logits, form="tv")
            alpha = (1.0 - tv).clamp_min(1e-10)  # [N]
            return -torch.log(alpha)

        if loss_type == "hybrid":
            ell, _tv = lk_tv_kl_per_pos(student_logits, teacher_logits, form="lk", eta=eta)
            return ell

        raise ValueError(f"Unknown lk_loss_type={loss_type!r}; expected 'alpha' or 'hybrid'.")

    def _compute_e2e_tv_loss(
        self,
        student_logits_pb: torch.Tensor,
        teacher_logits_pb: torch.Tensor,
        valid_mask_pb: torch.Tensor,
        vocab_chunk: Optional[int] = None,
    ):
        return e2e_tv_loss(
            student_logits_pb,
            teacher_logits_pb,
            valid_mask_pb,
            vocab_chunk,
            sp_size=self.sp_size,
            sp_group=self.sp_group if self.sp_size > 1 else None,
        )

    def _path_selector_sums(
        self,
        *,
        unary_logits: torch.Tensor,  # [B, N, V]
        hidden: torch.Tensor,  # [B, N, D]
        prev_token_ids: torch.Tensor,  # [B, N]
        label_ids: torch.Tensor,  # [B, N]
        objective_weights: torch.Tensor,  # [B, N]
        binary_mask: torch.Tensor,  # [B, N]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Un-normalized selector CE and diagnostic sums over one set of positions.

        ``label_ids`` is the token the selector must rank first — the corpus token,
        or the target model's argmax when that is what the unary head is trained
        against (the caller decides; see the selector block in ``_forward_full_loss``). The
        loss and both metrics read the same labels, so ``acc_sum`` always measures
        agreement with whatever acceptance is tested against.

        Everything here is position-local (each position reranks its own unary
        top-k under its own teacher-forced predecessor), so the caller is free to
        pass the whole batch or one chunk of blocks and normalize afterwards —
        both give identical results up to summation order.

        Returns ``(ce_weighted_sum, recall_sum, acc_sum, serving_count)``:

          * ``ce_weighted_sum``: objective-weighted K-way CE, the trained term.
          * ``recall_sum``: valid positions whose label was in the unary top-k;
            the selector's ceiling, since it can only rerank that set.
          * ``acc_sum`` / ``serving_count``: teacher-forced selector hits over
            exactly those recoverable positions (injected labels excluded, so
            the ratio is not inflated by labels serving could never pick).
        """
        selector = self._path_selector()
        candidate_ids = unary_logits.topk(selector.top_k, dim=-1).indices
        training_candidate_ids, target_positions, contains_target = selector_training_candidates(
            candidate_ids, label_ids
        )
        candidate_logits = selector.score_candidates(
            unary_logits, hidden, prev_token_ids, training_candidate_ids
        )

        # fp32 for the same reason as the unary CE: bf16 rounding flips
        # small-margin rankings, and here the whole term IS a ranking decision.
        ce = F.cross_entropy(
            candidate_logits.flatten(0, -2).float(),
            target_positions.flatten(),
            reduction="none",
        ).view_as(target_positions)
        ce_weighted_sum = (ce * objective_weights.float()).sum()

        with torch.no_grad():
            valid = binary_mask.float()
            recall_sum = (contains_target.float() * valid).sum()
            picked_ids = training_candidate_ids.gather(
                -1, candidate_logits.detach().argmax(dim=-1, keepdim=True)
            ).squeeze(-1)
            serving_valid = valid * contains_target.float()
            acc_sum = (picked_ids.eq(label_ids).float() * serving_valid).sum()
            serving_count = serving_valid.sum()

        return ce_weighted_sum, recall_sum, acc_sum, serving_count

    def _extra_distill_needed(self) -> bool:
        """Whether a subclass head needs the teacher logits even when KL/LK are
        off. DFlash: no. DSpark confidence head overrides to True."""
        return False

    def _compute_extra_loss(
        self,
        loss: torch.Tensor,
        flat_logits: torch.Tensor,
        teacher_logits_flat: Optional[torch.Tensor],
        flat_weights: torch.Tensor,
        loss_denom: torch.Tensor,
        prev_token_ids: torch.Tensor,
        n_blocks: int,
    ) -> Tuple[torch.Tensor, dict]:
        """Add subclass-specific loss terms on top of the DFlash objective.

        ``loss_denom`` is what the other ``flat_weights``-weighted terms divide by: the
        weighted count of this rank's tokens, of the whole SP group's under USP (so the
        gradient SUM over SP rebuilds the full-sequence mean). Returns ``(loss,
        extra_components)``, where ``extra_components`` holds detached scalars merged
        into ``loss_components`` for logging. DFlash adds nothing; DSpark adds e.g.
        ``{"confidence_loss": ...}``."""
        return loss, {}

    def _with_components(self, out: tuple, components: dict) -> tuple:
        """``out`` (a forward result) with ``components`` merged into its loss_components,
        and the attentive correction's, which only exist once the logits are computed."""
        out[5].update(components)
        out[5].update(self._acorr_components())
        out[5].update(self._index_components())
        return out

    def _compute_loss(
        self, batch: DFlashLossInputs, *, return_draft: bool, fusion_components: dict
    ) -> tuple:
        """Choose checkpointed chunks, decay-only chunks, or the full projection."""
        chunk = _dflash_loss_chunk()
        distill_active = (
            self.l1_loss_alpha > 0
            or (
                batch.teacher_available
                and (
                    self.lk_loss_weight > 0
                    or self.kl_loss_weight > 0
                    or self.e2e_tv_loss_weight > 0
                )
            )
            or self._extra_distill_needed()
        )
        # Checkpoint replay cannot reproduce subclass-specific loss hooks.
        if (
            chunk > 0
            and self.loss_checkpoint_chunks
            and type(self)._compute_extra_loss is DFlashLossMixin._compute_extra_loss
            and not self._extra_distill_needed()
        ):
            out = chunked_dflash_loss(
                self,
                hidden=batch.draft_hidden,
                targets=batch.target_ids,
                previous=batch.prev_token_ids,
                keep=batch.block_keep_mask,
                label_valid=batch.valid_label_mask,
                label_indices=batch.safe_label_indices,
                loss_mask=batch.loss_mask,
                head=batch.lm_head_weight,
                n_blocks=batch.n_blocks,
                anchors=batch.anchor_positions,
                teacher=batch.last_hidden_states,
                teacher_at_labels=batch.teacher_hidden_at_labels,
                target_norm=batch.target_norm,
                chunk=chunk,
                return_draft=return_draft,
            )
        elif chunk > 0 and self.loss_objective == "decay" and not distill_active:
            out = self._forward_chunked_decay(
                draft_hidden=batch.draft_hidden,
                target_ids=batch.target_ids,
                prev_token_ids=batch.prev_token_ids,
                block_keep_mask=batch.block_keep_mask,
                valid_label_mask=batch.valid_label_mask,
                safe_label_indices=batch.safe_label_indices,
                loss_mask=batch.loss_mask,
                lm_head_weight=batch.lm_head_weight,
                n_blocks=batch.n_blocks,
                anchor_positions=batch.anchor_positions,
                chunk=chunk,
                return_draft=return_draft,
            )
        else:
            return self._forward_full_loss(batch, return_draft, fusion_components)
        return self._with_components(out, fusion_components)

    @staticmethod
    @torch.no_grad()
    def _teacher_logits_at_labels(batch: DFlashLossInputs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project pre-norm teacher rows for KL/LK, TV, selector and confidence targets."""
        teacher_hidden_at_labels = batch.teacher_hidden_at_labels
        last_hidden_states = batch.last_hidden_states
        n_blocks = batch.n_blocks
        safe_label_indices = batch.safe_label_indices
        target_norm = batch.target_norm
        lm_head_weight = batch.lm_head_weight
        if teacher_hidden_at_labels is not None:
            teacher_hidden = teacher_hidden_at_labels
        else:
            teacher_label_indices = (safe_label_indices - 1).clamp(min=0)
            gather_idx = teacher_label_indices.unsqueeze(-1).expand(
                -1, -1, -1, last_hidden_states.size(-1)
            )
            teacher_hidden = torch.gather(
                last_hidden_states.unsqueeze(1).expand(-1, n_blocks, -1, -1),
                2,
                gather_idx,
            )
        if target_norm is not None:
            teacher_hidden = target_norm(teacher_hidden)
        teacher_hidden = teacher_hidden.to(lm_head_weight.dtype)
        teacher_logits = F.linear(teacher_hidden, lm_head_weight)
        teacher_logits_flat = teacher_logits.view(-1, teacher_logits.size(-1)).detach()
        # The token a greedy target would emit: the accept test at serving
        # time, so both the selector label and the teacher_acc metric read
        # it. Full-vocab argmax, hence computed once.
        teacher_ids_flat = teacher_logits_flat.argmax(dim=-1)
        return teacher_logits_flat, teacher_ids_flat

    def _mix_distillation(
        self,
        base_loss,
        flat_logits,
        teacher_logits_flat,
        flat_weights,
        distill_denom,
        weight_mask,
        *,
        lk_active,
        kl_active,
        e2e_tv_active,
    ):
        """Mix LK (preferred) or KL with the base loss, then add independent TV."""
        bsz, n_blocks, _ = weight_mask.shape
        device = weight_mask.device
        loss = base_loss
        kl_loss = torch.zeros((), device=device, dtype=base_loss.dtype)
        lk_loss = torch.zeros((), device=device, dtype=base_loss.dtype)
        e2e_tv_loss = torch.zeros((), device=device, dtype=base_loss.dtype)
        e2e_accept_len = None

        if lk_active:
            lk_per_position = self._compute_lk_loss(
                student_logits=flat_logits,
                teacher_logits=teacher_logits_flat,
                loss_type=self.lk_loss_type,
                eta=self.lk_eta,
            )
            lk_loss = ((lk_per_position * flat_weights.float()).sum() / distill_denom).to(
                base_loss.dtype
            )
            distill_w = max(0.0, min(1.0, self.lk_loss_weight))
            loss = (
                lk_loss
                if distill_w >= 1.0
                else distill_w * lk_loss + (1.0 - distill_w) * base_loss
            )
        elif kl_active:
            kl_per_position = self._compute_topk_kl_loss_variant_b(
                student_logits=flat_logits,
                teacher_logits=teacher_logits_flat,
                topk=self.kl_topk,
            )
            kl_loss = ((kl_per_position * flat_weights.float()).sum() / distill_denom).to(
                base_loss.dtype
            )
            distill_w = max(0.0, min(1.0, self.kl_loss_weight))
            loss = (
                kl_loss
                if distill_w >= 1.0
                else distill_w * kl_loss + (1.0 - distill_w) * base_loss
            )

        # TV is independent of KL/LK and bypasses flat_weights/decay.
        if e2e_tv_active and teacher_logits_flat is not None:
            vocab_size_e2e = flat_logits.size(-1)
            e2e_tv_loss, e2e_accept_len = self._compute_e2e_tv_loss(
                student_logits_pb=flat_logits.view(bsz, n_blocks, self.block_size, vocab_size_e2e),
                teacher_logits_pb=teacher_logits_flat.view(
                    bsz, n_blocks, self.block_size, vocab_size_e2e
                ),
                valid_mask_pb=weight_mask,
                vocab_chunk=self.e2e_tv_vocab_chunk,
            )
            loss = loss + self.e2e_tv_loss_weight * e2e_tv_loss

        return loss, kl_loss, lk_loss, e2e_tv_loss, e2e_accept_len

    @torch.no_grad()
    def _full_loss_metrics(
        self,
        batch: DFlashLossInputs,
        logits,
        teacher_logits_flat,
        teacher_ids_flat,
        weight_mask,
        loss_per_token_by_position,
        hc_candidates,
        hc_prev_top1,
    ):
        """Score serving choices on the unweighted mask; OPD proposals are separate."""
        bsz, n_blocks, _ = weight_mask.shape
        draft_hidden = batch.draft_hidden
        prev_token_ids = batch.prev_token_ids
        lm_head_weight = batch.lm_head_weight
        flat_targets = batch.target_ids.view(-1)
        flat_logits = logits.view(-1, logits.size(-1))
        binary_eval_mask = weight_mask.view(-1)
        pred_ids = self._greedy_draft_ids(
            logits,
            draft_hidden,
            prev_token_ids.view(bsz, -1),
        ).reshape(-1)
        correct = (pred_ids == flat_targets) & (binary_eval_mask > 0.5)
        actual_token_count = binary_eval_mask.sum().clamp(min=1e-6)
        accuracy = correct.sum().float() / actual_token_count

        # Per-position-within-block metrics (index 0 = anchor, masked out;
        # indices 1..block_size-1 correspond to 1..B-1 tokens past the anchor).
        binary_weights = binary_eval_mask.view(bsz, n_blocks, self.block_size)
        count_per_position = binary_weights.sum(dim=(0, 1))
        count_per_pos = count_per_position.clamp(min=1.0)

        loss_per_position = (loss_per_token_by_position * binary_weights).sum(
            dim=(0, 1)
        ) / count_per_pos
        acc_per_position = (correct.view(bsz, n_blocks, self.block_size).float()).sum(
            dim=(0, 1)
        ) / count_per_pos

        # ``acc_per_position`` above scores the serving draft token (selector
        # pick, else unary argmax) against the corpus token. The serving
        # accept test is ``draft token == target argmax``, so score that too
        # (MTP splits the same pair as acces / acces_gt). Teacher logits are
        # already materialised for the distill terms; absent only when every
        # distill term is off.
        teacher_acc_per_position = None
        if teacher_ids_flat is not None:
            correct_vs_teacher = (pred_ids == teacher_ids_flat) & (binary_eval_mask > 0.5)
            teacher_acc_per_position = (
                correct_vs_teacher.view(bsz, n_blocks, self.block_size).float()
            ).sum(dim=(0, 1)) / count_per_pos

        # Under sampling the target accepts a draft token with probability
        # min(1, p/q), which the greedy agreement above does not see: sum_v
        # min(p_v, q_v) when the drafter samples, p of its token when it proposes
        # its argmax (vLLM's default, the draft then counting as one-hot).
        sample_accept_per_position = argmax_accept_per_position = None
        if self.eval_accept_temperature and not self.training and teacher_logits_flat is not None:
            sampled, proposed = _accept_rates(
                flat_logits, teacher_logits_flat, pred_ids, self.eval_accept_temperature
            )
            sample_accept_per_position, argmax_accept_per_position = (
                (rate.view(bsz, n_blocks, self.block_size) * binary_weights).sum(dim=(0, 1))
                / count_per_pos
                for rate in (sampled, proposed)
            )

        teacher_metrics = {}
        if teacher_acc_per_position is not None:
            # Per-position tensor, not a scalar: reduced by the trainer's
            # count-weighted position reducer, not ``_reduce_loss_components``.
            teacher_metrics["teacher_acc_per_position"] = teacher_acc_per_position
        if sample_accept_per_position is not None:
            teacher_metrics["sample_accept_per_position"] = sample_accept_per_position
            teacher_metrics["argmax_accept_per_position"] = argmax_accept_per_position
        correction_metrics = {}
        if hc_candidates is not None:
            # Acceptance is tested against the target's argmax; the corpus token
            # stands in when no teacher logits were computed. The per-position tensor
            # goes through the trainer's count-weighted position reducer.
            hc_labels = teacher_ids_flat if teacher_ids_flat is not None else flat_targets
            hc_hits = _hc_topk_hits(hc_candidates, hc_labels, binary_weights)
            correction_metrics["hc_topk_recall"] = (
                hc_hits.sum() / binary_eval_mask.sum().clamp(min=1e-6)
            ).detach()
            correction_metrics["hc_topk_recall_per_position"] = (hc_hits / count_per_pos).detach()
        if hc_prev_top1 is not None:
            # Slots >= 2 split by whether the previous token tops the previous slot's
            # uncorrected logits; labelled like hc_topk_recall.
            labels = teacher_ids_flat if teacher_ids_flat is not None else flat_targets
            later = (binary_weights[:, :, 2:] > 0.5).reshape(-1)
            top1 = hc_prev_top1.view(bsz, n_blocks, -1)[:, :, 2:].reshape(-1)
            hit = (pred_ids == labels).view(bsz, n_blocks, -1)[:, :, 2:].reshape(-1)
            expected, other = later & top1, later & ~top1
            correction_metrics["hc_prev_top1_rate"] = (
                expected.sum() / later.sum().clamp(min=1)
            ).float()
            correction_metrics["hc_acc_prev_top1"] = (
                (hit & expected).sum() / expected.sum().clamp(min=1)
            ).float()
            correction_metrics["hc_acc_prev_other"] = (
                (hit & other).sum() / other.sum().clamp(min=1)
            ).float()
        if (
            self.hc_topk_diag
            and not self.training
            and self.sp_size == 1
            and getattr(self.draft_model, "hidden_correction", None) is not None
        ):
            correction_metrics.update(
                self._hc_topk_diag(
                    draft_hidden=draft_hidden,
                    prev_token_ids=prev_token_ids,
                    lm_head_weight=lm_head_weight,
                    teacher_ids_flat=teacher_ids_flat,
                    binary_eval_mask=binary_eval_mask,
                    n_blocks=n_blocks,
                )
            )

        return (
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            teacher_metrics,
            correction_metrics,
        )

    def _forward_full_loss(
        self, batch: DFlashLossInputs, return_draft: bool, fusion_components: dict
    ) -> tuple:
        """Project all draft logits at once, including any subclass heads."""
        draft_hidden = batch.draft_hidden
        n_blocks = batch.n_blocks
        target_ids = batch.target_ids
        prev_token_ids = batch.prev_token_ids
        lm_head_weight = batch.lm_head_weight
        bsz = target_ids.shape[0]
        # Use the same head hook for full and chunked projections.
        logits = self._compute_draft_logits(draft_hidden, lm_head_weight, prev_token_ids, n_blocks)
        hc_candidates = self._hc_topk_candidates
        hc_prev_top1 = self._hc_prev_top1

        # Cast to fp32 before CE / argmax so bf16 rounding does not perturb
        # small-margin token rankings (local override of FSDP's bf16 compute).
        if self.fp32_lm_head:
            logits = logits.float()

        weight_mask = dflash_weight_mask(
            batch.block_keep_mask,
            batch.valid_label_mask,
            batch.safe_label_indices,
            batch.loss_mask,
            self.first_pred_slot,
        )

        # Binary mask BEFORE objective weighting — accuracy measures "did we
        # predict correctly?" uniformly; weighting only shapes gradient.
        binary_eval_mask = weight_mask.view(-1)

        # Per-token loss: ce_loss_alpha*CE + l1_loss_alpha*L1.
        vocab_size = logits.size(-1)
        flat_logits = logits.view(-1, vocab_size)
        flat_targets = target_ids.view(-1)
        ce_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")

        loss_per_token = self.ce_loss_alpha * ce_per_token
        l1_per_token = None
        if self.l1_loss_alpha > 0:
            last_hidden_states = batch.last_hidden_states
            teacher_hidden_at_labels = batch.teacher_hidden_at_labels
            safe_label_indices = batch.safe_label_indices
            target_norm = batch.target_norm
            if last_hidden_states is None and teacher_hidden_at_labels is None:
                raise ValueError(
                    "DFlash L1 distillation (l1_loss_alpha > 0) requires target "
                    "last_hidden_states; set inference.store_last_hidden_states=true in the "
                    "run config."
                )
            with torch.no_grad():
                if teacher_hidden_at_labels is not None:
                    aligned_hidden = teacher_hidden_at_labels.reshape(
                        bsz, n_blocks * self.block_size, -1
                    )
                else:
                    tgt_idx = (safe_label_indices - 1).clamp(min=0)
                    hdim = last_hidden_states.size(-1)
                    gather_idx = tgt_idx.reshape(bsz, -1, 1).expand(-1, -1, hdim)
                    aligned_hidden = torch.gather(last_hidden_states, 1, gather_idx)
                # last_hidden_states is the pre-`norm` slot under vllm capture;
                # apply the target's final RMSNorm before lm_head so the L1
                # teacher matches the KL/LK teacher and the target's real output.
                if target_norm is not None:
                    aligned_hidden = target_norm(aligned_hidden)
                aligned_hidden = aligned_hidden.to(lm_head_weight.dtype)
                target_logits = F.linear(aligned_hidden, lm_head_weight).view(-1, vocab_size)
            l1_per_token = self._compute_l1_loss(flat_logits, target_logits)
            loss_per_token = loss_per_token + self.l1_loss_alpha * l1_per_token

        # Per-position metric uses pure CE (objective-independent).
        loss_per_token_by_position = ce_per_token.view(bsz, n_blocks, self.block_size)

        # Objective weighting: exp-decay or D-PACE continuation value.
        objective_weights = weight_mask
        if self.loss_objective == "decay":
            objective_weights = decay_weights(
                weight_mask, self.first_pred_slot, self.loss_decay_gamma
            )
        elif self.loss_objective == "dpace":
            objective_weights = dpace_weights(
                weight_mask, loss_per_token_by_position, self.first_pred_slot, self.dpace_alpha
            )

        flat_weights = objective_weights.view(-1)
        valid_token_count = flat_weights.sum()
        binary_token_count = binary_eval_mask.sum()
        loss_num = (loss_per_token * flat_weights).sum()

        if self.sp_size > 1:
            # Only all-reduce the counts (detached). Each rank's loss = local_sum /
            # global_count; SP grad SUM reconstructs the full-sequence mean grad.
            # The unweighted count rides the same collective so the selector can
            # normalize by it without a second barrier.
            counts = torch.stack([valid_token_count.detach(), binary_token_count.detach()])
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=self.sp_group)
            global_binary_count = counts[1]
            loss_denom = counts[0].clamp(min=1e-6)
            # Keep the context gather on the backward graph even when this shard
            # has zero supervised tokens (else peers enter reduce-scatter and we don't).
            connect = draft_hidden.sum() * 0.0
            loss = loss_num / loss_denom + connect
        else:
            global_binary_count = binary_token_count
            loss_denom = valid_token_count.clamp(min=1e-6)
            loss = loss_num / loss_denom

        # A subclass head can require teacher logits even with distillation off.
        base_loss = loss
        teacher_available = batch.teacher_available
        lk_active = self.lk_loss_weight > 0.0 and teacher_available
        kl_active = (not lk_active) and self.kl_loss_weight > 0.0 and teacher_available
        e2e_tv_active = self.e2e_tv_loss_weight > 0.0 and teacher_available
        want_teacher = lk_active or kl_active or e2e_tv_active or self._extra_distill_needed()

        teacher_logits_flat = None
        teacher_ids_flat = None
        if want_teacher and teacher_available:
            teacher_logits_flat, teacher_ids_flat = self._teacher_logits_at_labels(batch)

        # Distill terms use the same global count under USP as the CE term.
        distill_denom = (
            loss_denom.float() if self.sp_size > 1 else valid_token_count.float().clamp(min=1e-6)
        )
        # Same local_sum / global_count contract, but over the unweighted mask —
        # the denominator the selector needs when it opts out of objective
        # weighting (``path_selector_objective_weighting=False``).
        binary_denom = global_binary_count.float()
        loss, kl_loss, lk_loss, e2e_tv_loss, e2e_accept_len = self._mix_distillation(
            base_loss,
            flat_logits,
            teacher_logits_flat,
            flat_weights,
            distill_denom,
            weight_mask,
            lk_active=lk_active,
            kl_active=kl_active,
            e2e_tv_active=e2e_tv_active,
        )

        # The selector reranks the serving logits but reads the pre-correction hidden.
        selector_components: dict = {}
        if self._path_selector() is not None and self.path_selector_loss_alpha != 0.0:
            # The K-way CE is a hard-label ranking term, so its label has to name the
            # token the unary head is pushed toward. The corpus token qualifies only
            # while the corpus CE actually carries weight: KL/LK displace that term
            # (fully at weight 1.0) and ce_loss_alpha=0 drops it outright, either way
            # leaving the drafter aligned to the target — whose argmax is also what
            # acceptance is tested against at serving time. Labelling the selector
            # with the corpus token there would train it to rank a token the verifier
            # rejects wherever the two disagree. Note that e2e-TV alone does not flip
            # the label: it is added on top of the CE rather than replacing it, so a
            # nonzero ce_loss_alpha still trains the tokens against the corpus.
            corpus_ce_active = self.ce_loss_alpha > 0.0 and not (lk_active or kl_active)
            selector_label_ids = target_ids.view(bsz, -1)
            if (
                self.path_selector_teacher_labels
                and not corpus_ce_active
                and teacher_ids_flat is not None
            ):
                selector_label_ids = teacher_ids_flat.view(bsz, -1)
            # Numerator and denominator must use the same weights, or the term
            # stops being a weighted mean of the K-way CE.
            sel_weights, sel_denom = (
                (objective_weights, distill_denom)
                if self.path_selector_objective_weighting
                else (weight_mask, binary_denom)
            )
            sel_ce_sum, sel_recall_sum, sel_acc_sum, sel_serving = self._path_selector_sums(
                unary_logits=logits,
                hidden=draft_hidden,
                prev_token_ids=prev_token_ids.view(bsz, -1),
                label_ids=selector_label_ids,
                objective_weights=sel_weights.view(bsz, -1),
                binary_mask=weight_mask.view(bsz, -1),
            )
            # Clamped: a fully masked micro-batch leaves the denominator at 0, and
            # the numerator is 0 there too, so the term must read 0 and not NaN.
            selector_loss = (sel_ce_sum / sel_denom.clamp(min=1e-6)).to(base_loss.dtype)
            loss = loss + self.path_selector_loss_alpha * selector_loss
            selector_components = {
                "selector_loss": selector_loss.detach(),
                "selector_recall": (
                    sel_recall_sum / binary_eval_mask.sum().clamp(min=1e-6)
                ).detach(),
                "selector_acc": (sel_acc_sum / sel_serving.clamp(min=1e-6)).detach(),
            }

        # Subclass extra-loss hook (DSpark confidence head; no-op for DFlash).
        loss, extra_components = self._compute_extra_loss(
            loss,
            flat_logits,
            teacher_logits_flat,
            flat_weights,
            distill_denom,
            prev_token_ids,
            n_blocks,
        )

        # Gate sparsity applies to the final total regardless of distillation.
        if self.gate_entropy_weight > 0 and hasattr(self.draft_model, "gate_entropy"):
            loss = loss + self.gate_entropy_weight * self.draft_model.gate_entropy()

        (
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            teacher_metrics,
            correction_metrics,
        ) = self._full_loss_metrics(
            batch,
            logits,
            teacher_logits_flat,
            teacher_ids_flat,
            weight_mask,
            loss_per_token_by_position,
            hc_candidates,
            hc_prev_top1,
        )

        # Single registration point for all loss terms (for logging). Components
        # are the PURE objective-weighted means of each term (``ce`` and ``l1``
        # separately, not the ``ce_α·ce + l1_α·l1`` combination), so they read as
        # an interpretable decomposition; ``kl``/``lk`` are the distill terms; the
        # extra-loss hook merges its own named components (e.g. confidence_loss).
        # Add a term here + list its key in the trainer's
        # ``_extra_loss_component_keys`` — never change the tuple arity.
        ce_component = (ce_per_token.detach() * flat_weights).sum() / valid_token_count.clamp(
            min=1e-6
        )
        loss_components = {
            "ce_loss": ce_component.detach(),
            "kl_loss": kl_loss.detach(),
            "lk_loss": lk_loss.detach(),
            "e2e_tv_loss": e2e_tv_loss.detach(),
        }
        if l1_per_token is not None:
            loss_components["l1_loss"] = (
                (l1_per_token.detach() * flat_weights.float()).sum()
                / valid_token_count.clamp(min=1e-6).float()
            ).detach()
        if e2e_accept_len is not None:
            # Expected accepted length under the sampling-mode coupling
            # (Σ_v min(p,q) is exactly the speculative-sampling accept rate), so
            # it reads as an upper companion to the greedy ``simulated_acc_len``.
            loss_components["e2e_accept_len"] = e2e_accept_len.detach()
        loss_components.update(teacher_metrics)
        loss_components.update(selector_components)
        loss_components.update(fusion_components)
        loss_components.update(self._acorr_components())
        loss_components.update(self._index_components())
        loss_components.update(extra_components)
        loss_components.update(correction_metrics)

        result = (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            loss_components,
        )
        if return_draft:
            # Half on-policy OPD: hand back the grad-carrying draft hidden + the
            # (detached) proposal ids / anchors so the trainer can build the tree,
            # score it on the target, and add the OPD-KL term. proposals[..,0] is
            # the anchor slot.
            opd = {
                "draft_hidden": draft_hidden,
                "proposals": logits.detach().view(bsz, n_blocks, self.block_size, -1).argmax(-1),
                "anchor_positions": batch.anchor_positions,
                "block_keep_mask": batch.block_keep_mask,
            }
            return (*result, opd)
        return result

    def _forward_chunked_decay(
        self,
        *,
        draft_hidden: torch.Tensor,
        target_ids: torch.Tensor,
        prev_token_ids: torch.Tensor,
        block_keep_mask: torch.Tensor,
        valid_label_mask: torch.Tensor,
        safe_label_indices: torch.Tensor,
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        n_blocks: int,
        anchor_positions: torch.Tensor,
        chunk: int,
        return_draft: bool,
    ):
        """Memory-lean equivalent of ``forward``'s decay + no-distill tail.

        Projects draft logits one block-group at a time instead of materializing
        the full ``[B, n_blocks*block_size, V]`` tensor (and its CE gradient) at
        once. Numerically equals the full path up to summation order; gated on in
        ``_compute_loss`` only when the objective is decay and no distillation / subclass
        teacher head is active, so every value here mirrors the corresponding full
        path line exactly. Chunk unit is blocks, so per-block-position weighting
        (decay) and metrics stay intact.
        """
        bsz = draft_hidden.shape[0]
        device = draft_hidden.device
        bs = self.block_size
        D = draft_hidden.shape[-1]

        if not getattr(self, "_dflash_chunk_logged", False):
            logger.info(
                "DFlash chunked-projection loss active "
                f"(ANGELSPEC_DFLASH_LOSS_CHUNK={chunk} rows, {max(1, chunk // bs)} blocks/chunk)"
            )
            self._dflash_chunk_logged = True

        binary_eval_mask = dflash_weight_mask(
            block_keep_mask, valid_label_mask, safe_label_indices, loss_mask, self.first_pred_slot
        )
        objective_weights = decay_weights(
            binary_eval_mask, self.first_pred_slot, self.loss_decay_gamma
        )
        valid_token_count = objective_weights.view(-1).sum().clamp(min=1e-6)
        actual_token_count = binary_eval_mask.view(-1).sum().clamp(min=1e-6)
        count_per_position = binary_eval_mask.sum(dim=(0, 1))
        count_per_pos = count_per_position.clamp(min=1.0)

        blocks_per_chunk = max(1, chunk // bs)
        dh = draft_hidden.view(bsz, n_blocks, bs, D)

        loss_num = draft_hidden.new_zeros(())
        ce_comp_num = draft_hidden.new_zeros(())
        correct_num = torch.zeros((), device=device)
        loss_pos_num = torch.zeros(bs, device=device)
        acc_pos_num = torch.zeros(bs, device=device)
        proposals = (
            torch.empty(bsz, n_blocks, bs, dtype=torch.long, device=device)
            if return_draft
            else None
        )
        # Path selector is position-local, so it accumulates per chunk and
        # normalizes once below — same value as the full path. This path is only
        # taken when no distillation is active, so the corpus token is still what
        # the unary CE trains and therefore the selector's label (see ``_forward_full_loss``).
        selector_active = (
            self._path_selector() is not None and self.path_selector_loss_alpha != 0.0
        )
        sel_ce_num = draft_hidden.new_zeros(())
        sel_recall_num = torch.zeros((), device=device)
        sel_acc_num = torch.zeros((), device=device)
        sel_serving_num = torch.zeros((), device=device)
        sel_weights = (
            objective_weights if self.path_selector_objective_weighting else binary_eval_mask
        )
        hc_hits_num = torch.zeros(bs, device=device)

        for start in range(0, n_blocks, blocks_per_chunk):
            end = min(start + blocks_per_chunk, n_blocks)
            nb = end - start
            dh_chunk = dh[:, start:end].reshape(bsz, nb * bs, D)
            # Keep prev_token_ids [B, nb, bs] (not flattened): the logits hook
            # indexes it as [B, n_blocks, block_size] for the hidden correction
            # and the DSpark Markov head, matching the non-chunked path.
            prev_chunk = prev_token_ids[:, start:end]
            logits_chunk = self._compute_draft_logits(
                dh_chunk, lm_head_weight, prev_chunk, nb, block_start=start
            )
            if self.fp32_lm_head:
                logits_chunk = logits_chunk.float()
            flat = logits_chunk.view(-1, logits_chunk.size(-1))
            tgt = target_ids[:, start:end].reshape(-1)
            if self._hc_topk_candidates is not None:
                hc_hits_num = hc_hits_num + _hc_topk_hits(
                    self._hc_topk_candidates, tgt, binary_eval_mask[:, start:end]
                )
            ce = F.cross_entropy(flat, tgt, reduction="none")

            w = objective_weights[:, start:end].reshape(-1)
            loss_num = loss_num + (self.ce_loss_alpha * ce * w).sum()
            ce_comp_num = ce_comp_num + (ce.detach() * w).sum()

            if selector_active:
                chunk_ce, chunk_recall, chunk_acc, chunk_serving = self._path_selector_sums(
                    unary_logits=logits_chunk,
                    hidden=dh_chunk,
                    prev_token_ids=prev_chunk.reshape(bsz, -1),
                    label_ids=target_ids[:, start:end].reshape(bsz, -1),
                    objective_weights=sel_weights[:, start:end].reshape(bsz, -1),
                    binary_mask=binary_eval_mask[:, start:end].reshape(bsz, -1),
                )
                sel_ce_num = sel_ce_num + chunk_ce
                sel_recall_num = sel_recall_num + chunk_recall
                sel_acc_num = sel_acc_num + chunk_acc
                sel_serving_num = sel_serving_num + chunk_serving

            with torch.no_grad():
                b = binary_eval_mask[:, start:end].reshape(-1)
                pred = self._greedy_draft_ids(
                    logits_chunk,
                    dh_chunk,
                    prev_chunk.reshape(bsz, -1),
                ).reshape(-1)
                correct = (pred == tgt) & (b > 0.5)
                correct_num = correct_num + correct.sum().float()
                loss_pos_num = loss_pos_num + (ce.view(bsz, nb, bs) * b.view(bsz, nb, bs)).sum(
                    dim=(0, 1)
                )
                acc_pos_num = acc_pos_num + correct.view(bsz, nb, bs).float().sum(dim=(0, 1))
                if proposals is not None:
                    proposals[:, start:end] = pred.view(bsz, nb, bs)

        if self.sp_size > 1:
            # Both counts ride one collective; the second is the denominator the
            # selector needs when it opts out of objective weighting.
            counts = torch.stack([valid_token_count.detach(), actual_token_count.detach()])
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=self.sp_group)
            connect = draft_hidden.sum() * 0.0
            loss_denom = counts[0].clamp(min=1e-6)
            binary_denom = counts[1].clamp(min=1e-6)
            loss = loss_num / loss_denom + connect
        else:
            loss_denom = valid_token_count
            binary_denom = actual_token_count
            loss = loss_num / loss_denom

        selector_components: dict = {}
        if selector_active:
            sel_denom = loss_denom if self.path_selector_objective_weighting else binary_denom
            selector_loss = (sel_ce_num / sel_denom.float()).to(loss.dtype)
            loss = loss + self.path_selector_loss_alpha * selector_loss
            selector_components = {
                "selector_loss": selector_loss.detach(),
                "selector_recall": (sel_recall_num / actual_token_count).detach(),
                "selector_acc": (sel_acc_num / sel_serving_num.clamp(min=1e-6)).detach(),
            }

        if self.gate_entropy_weight > 0 and hasattr(self.draft_model, "gate_entropy"):
            loss = loss + self.gate_entropy_weight * self.draft_model.gate_entropy()
        accuracy = correct_num / actual_token_count
        loss_per_position = loss_pos_num / count_per_pos
        acc_per_position = acc_pos_num / count_per_pos

        zero = torch.zeros((), device=device, dtype=loss.dtype)
        loss_components = {
            "ce_loss": (ce_comp_num / valid_token_count.clamp(min=1e-6)).detach(),
            "kl_loss": zero,
            "lk_loss": zero,
            **selector_components,
        }
        if self.hidden_correction_topk:
            # No distillation on this path, so the corpus token is the label.
            loss_components["hc_topk_recall"] = (hc_hits_num.sum() / actual_token_count).detach()
            loss_components["hc_topk_recall_per_position"] = (hc_hits_num / count_per_pos).detach()

        if return_draft:
            opd = {
                "draft_hidden": draft_hidden,
                "proposals": proposals,
                "anchor_positions": anchor_positions,
                "block_keep_mask": block_keep_mask,
            }
            return (
                loss,
                accuracy,
                loss_per_position,
                acc_per_position,
                count_per_position,
                loss_components,
                opd,
            )
        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            loss_components,
        )
