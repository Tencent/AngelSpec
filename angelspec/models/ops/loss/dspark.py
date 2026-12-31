"""DSpark and DFly2 confidence targets, auxiliary BCE and calibration metrics."""

import torch
import torch.nn.functional as F

from angelspec.models.ops.loss.dflash import (
    _DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT,
    _dflash_e2e_tv_vocab_chunk,
)


class DSparkLossMixin:
    """Add the confidence objective through the DFlash loss hooks."""

    def _extra_distill_needed(self) -> bool:
        """Confidence head needs the teacher logits (for the accept-rate target)."""
        return (
            getattr(self.draft_model, "confidence_head", None) is not None
            and self.confidence_head_alpha > 0
        )

    @torch.no_grad()
    def _accept_rate(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """Per-position ``Σ_v min(p_v, q_v) = 1 - 0.5·L1(p, q)`` in [0, 1]. Returns [N].

        The target is detached, so it is streamed over the vocab like the e2e-TV
        term: only one chunk of full-vocab fp32 probabilities is alive at a time.
        """
        vocab_chunk = self.e2e_tv_vocab_chunk
        if vocab_chunk is None or vocab_chunk <= 0:
            vocab_chunk = _dflash_e2e_tv_vocab_chunk() or _DFLASH_E2E_TV_VOCAB_CHUNK_DEFAULT
        t_lse = torch.logsumexp(teacher_logits.float(), dim=-1, keepdim=True)
        s_lse = torch.logsumexp(student_logits.float(), dim=-1, keepdim=True)
        rate = torch.zeros(
            student_logits.shape[:-1], dtype=torch.float32, device=student_logits.device
        )
        for start in range(0, student_logits.size(-1), vocab_chunk):
            end = start + vocab_chunk
            p = torch.exp(teacher_logits[..., start:end].float() - t_lse)
            q = torch.exp(student_logits[..., start:end].float() - s_lse)
            rate += torch.minimum(p, q).sum(dim=-1)
        return rate.clamp_(0.0, 1.0)

    def _compute_extra_loss(
        self,
        loss: torch.Tensor,
        flat_logits: torch.Tensor,
        teacher_logits_flat,
        flat_weights: torch.Tensor,
        loss_denom: torch.Tensor,
        prev_token_ids: torch.Tensor,
        n_blocks: int,
    ):
        """Add the confidence-head BCE against the empirical accept rate.

        Uses the same objective-weighted mask (``flat_weights``) and denominator
        (``loss_denom``, SP-global under USP) as the DFlash CE / distillation terms.
        The logged ``confidence_loss`` / ``confidence_mae`` are means over this rank's
        tokens, like ``ce_loss``, since the trainer averages logged components over
        ranks. Returns ``(loss, {"confidence_loss": ...})`` for shared logging.
        """
        confidence_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)

        # Confidence BCE needs the teacher accept-rate target; skip when the head
        # is off or target last_hidden_states weren't delivered this step.
        if not self._extra_distill_needed() or teacher_logits_flat is None:
            return loss, {"confidence_loss": confidence_loss.detach()}

        accept_rate = self._accept_rate(flat_logits, teacher_logits_flat)  # [N]

        confidence_pred = self._confidence_logits(prev_token_ids)
        conf_bce = F.binary_cross_entropy_with_logits(
            confidence_pred, accept_rate.detach(), reduction="none"
        )
        weights = flat_weights.float()
        conf_sum = (conf_bce * weights).sum()
        local_denom = weights.sum().clamp(min=1e-6)
        with torch.no_grad():
            # BCE on a soft target has an entropy floor; the absolute error reads
            # calibration directly.
            confidence_mae = (
                (confidence_pred.sigmoid() - accept_rate).abs() * weights
            ).sum() / local_denom

        loss = loss + self.confidence_head_alpha * (conf_sum / loss_denom.float()).to(loss.dtype)
        return loss, {
            "confidence_loss": (conf_sum.detach() / local_denom).to(loss.dtype),
            "confidence_mae": confidence_mae,
        }
