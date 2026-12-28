"""DSpark and DFly2 prediction heads and their training-time projections."""

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from angelspec.models.draft.dspark import DSparkConfig


class VanillaMarkov(nn.Module):
    """Low-rank learned bigram (Markov) logit bias on the previous token."""

    def __init__(
        self,
        *,
        vocab_size: int,
        markov_rank: int,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self.markov_head_type = "vanilla"
        assert (
            self.markov_rank > 0
        ), f"VanillaMarkov requires markov_rank > 0, got {self.markov_rank}."
        self.markov_w1 = nn.Embedding(self.vocab_size, self.markov_rank)
        # TODO: markov_w2 out_features should match "draft_vocab_size" if pruning is used.
        self.markov_w2 = nn.Linear(self.markov_rank, self.vocab_size, bias=False)

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def project_bias(self, latent_states: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(latent_states)

    def compute_step_bias(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.project_bias(self.get_prev_embeddings(token_ids))

    def apply_block_logits(
        self,
        base_logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        if base_logits.size(2) == 0:
            return base_logits
        bias = self.compute_step_bias(token_ids)
        return base_logits + bias


class AcceptRatePredictor(nn.Module):
    """Per-position acceptance-probability head (linear projection to a logit)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)


def build_markov_head(config) -> Optional[nn.Module]:
    markov_rank = int(getattr(config, "markov_rank", 0))
    assert markov_rank >= 0, f"markov_rank must be >= 0, got {markov_rank}"
    if markov_rank == 0:
        return None

    markov_head_type = str(getattr(config, "markov_head_type", "vanilla")).lower()
    if markov_head_type == "vanilla":
        return VanillaMarkov(
            vocab_size=config.vocab_size,
            markov_rank=markov_rank,
        )
    raise NotImplementedError(
        f"markov_head_type={markov_head_type!r} is not supported yet; only 'vanilla' "
        "is implemented in AngelSpec as it is recommended by the authors."
    )


class DSparkHeadsMixin:
    """Optional Markov and confidence heads shared by DSpark and DFly2.

    Keep the modules on the drafter so checkpoint keys and FSDP ownership
    stay the same. The wrapper consumes the pre-norm tensor during loss computation.
    """

    def _init_prediction_heads(self, config: "DSparkConfig") -> None:
        super()._init_prediction_heads(config)

        self.markov_rank = int(getattr(config, "markov_rank", 0))
        self.confidence_head_with_markov = bool(
            getattr(config, "confidence_head_with_markov", True)
        )
        self.confidence_head_with_lc = bool(getattr(config, "confidence_head_with_lc", False))

        self.markov_head = build_markov_head(config)

        self.confidence_head: Optional[nn.Module] = None
        if getattr(config, "enable_confidence_head", False):
            conf_input_dim = self.hidden_size
            if self.confidence_head_with_markov:
                if self.markov_head is None:
                    raise ValueError(
                        "confidence_head_with_markov=True requires a Markov head (markov_rank > 0)."
                    )
                conf_input_dim += self.markov_rank
            if self.confidence_head_with_lc:
                if self.logit_correction is None:
                    raise ValueError(
                        "confidence_head_with_lc=True requires a LogitCorrection head "
                        "(enable_logit_correction=True)."
                    )
                conf_input_dim += self.logit_correction.rank
            self.confidence_head = AcceptRatePredictor(conf_input_dim)
        self.confidence_hidden: Optional[torch.Tensor] = None


class DSparkLogitsMixin:
    """Wrapper hooks: apply the drafter-owned heads and reuse features for confidence."""

    def _compute_draft_logits(
        self,
        draft_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        prev_token_ids: torch.Tensor,
        n_blocks: int,
        block_start: int = 0,
    ) -> torch.Tensor:
        """Compute teacher-forced logits and cache the confidence features."""
        bsz = draft_hidden.size(0)
        backbone_hidden = draft_hidden
        draft_hidden = self._apply_hidden_correction(draft_hidden, prev_token_ids, block_start)
        self._dspark_hidden_4d = draft_hidden.view(bsz, n_blocks, self.block_size, -1)

        logits = F.linear(draft_hidden, lm_head_weight)
        if getattr(self.draft_model, "confidence_head_with_lc", False):
            logits, lc_low = self._apply_logit_correction(
                logits, backbone_hidden, prev_token_ids, return_low_rank=True
            )
            self._dspark_lc_low_4d = (
                None if lc_low is None else lc_low.view(bsz, n_blocks, self.block_size, -1)
            )
        else:
            logits = self._apply_logit_correction(logits, backbone_hidden, prev_token_ids)
            self._dspark_lc_low_4d = None

        # Markov-biased draft logits (teacher-forced previous token).
        if getattr(self.draft_model, "markov_head", None) is not None:
            logits_4d = self.draft_model.markov_head.apply_block_logits(
                logits.view(bsz, n_blocks, self.block_size, -1),
                token_ids=prev_token_ids,
            )
            logits = logits_4d.reshape(bsz, n_blocks * self.block_size, -1)

        return logits

    def _confidence_logits(self, prev_token_ids: torch.Tensor) -> torch.Tensor:
        """Combine the cached hidden, Markov and low-rank correction features."""
        hidden_4d = self._dspark_hidden_4d
        if getattr(self.draft_model.config, "confidence_on_prenorm_hidden", False):
            hidden_4d = self.draft_model.confidence_hidden.reshape(hidden_4d.shape)
        conf_parts = [hidden_4d]
        if getattr(self.draft_model, "confidence_head_with_markov", False):
            prev_emb = self.draft_model.markov_head.get_prev_embeddings(prev_token_ids).to(
                hidden_4d.dtype
            )
            conf_parts.append(prev_emb)
        if getattr(self.draft_model, "confidence_head_with_lc", False):
            if self._dspark_lc_low_4d is None:
                raise RuntimeError(
                    "confidence_head_with_lc=True expected cached LC low-rank states from "
                    "_compute_draft_logits."
                )
            conf_parts.append(self._dspark_lc_low_4d.to(hidden_4d.dtype))
        conf_features = torch.cat(conf_parts, dim=-1) if len(conf_parts) > 1 else hidden_4d
        if self.confidence_detach:
            conf_features = conf_features.detach()

        return self.draft_model.confidence_head(conf_features).float().reshape(-1)
