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

"""Previous-token corrections before and after the DFlash LM head.

The draft model owns these layers directly so checkpoint keys do not depend on
how the training wrapper applies them.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from angelspec.models.draft.dflash_norm import DFlashRMSNorm


class HiddenStatesCorrection(nn.Module):
    """TreeFlash hidden-states correction (formula (1)), residual + zero-init::

        h'_{t+i} = h_{t+i} + SwiGLU( norm(h_{t+i}) :: norm(e_{t+i-1}) )

    ``e_{t+i-1}`` is the previous (teacher-forced) token embedding, ``::`` is
    feature-dim concat. The output projection is zero-initialized, so the
    correction starts at 0 and the model degenerates back to plain DFlash.

    With an ``attention`` (:class:`~angelspec.models.heads.attentive_correction.
    AttentiveCorrection`, ``attentive_correction`` in the config) the correction also
    reads a draft layer's context again from the same two normalized inputs, when the
    caller passes that context.
    """

    def __init__(
        self,
        hidden_size: int,
        embed_size: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        attention: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_size = int(embed_size)
        self.intermediate_size = int(intermediate_size)
        self.attention = attention

        # Normalize each stream independently before concat so the hidden state
        # and the differently-scaled token embedding contribute comparably.
        self.hidden_norm = DFlashRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.embed_norm = DFlashRMSNorm(self.embed_size, eps=rms_norm_eps)

        in_features = self.hidden_size + self.embed_size
        self.gate_proj = nn.Linear(in_features, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(in_features, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        # Residual zero-init: correction starts at 0 -> exactly recovers DFlash.
        nn.init.zeros_(self.down_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_token_embeds: torch.Tensor,
        context: Optional[dict] = None,
        attention_stats: Optional[dict] = None,
    ) -> torch.Tensor:
        """Apply the residual correction.

        Args:
            hidden_states: ``[B, ..., hidden_size]`` drafter output hidden states.
            prev_token_embeds: ``[B, ..., embed_size]`` previous-token embeddings
                (same leading shape as ``hidden_states``).
            context: what ``attention`` reads for these slots (its ``position_ids``,
                ``latent`` and ``indices`` arguments); ``None`` leaves it out.
            attention_stats: filled, when given and the attention ran, with the squared
                norms of its output and of ``hidden_states`` over the slots it read for.

        Returns:
            Corrected hidden states, same shape/dtype as ``hidden_states``.
        """
        h_norm = self.hidden_norm(hidden_states)
        e_norm = self.embed_norm(prev_token_embeds.to(hidden_states.dtype))
        gate_in = torch.cat([h_norm, e_norm], dim=-1)
        delta = self.down_proj(F.silu(self.gate_proj(gate_in)) * self.up_proj(gate_in))
        delta = delta.to(hidden_states.dtype)
        if self.attention is not None and context is not None:
            read, alive = self.attention(h_norm, e_norm, **context, stats=attention_stats)
            delta = delta + read.to(delta.dtype)
            if attention_stats is not None:
                with torch.no_grad():
                    live = alive.unsqueeze(-1).float()
                    attention_stats["attention"] = (read.float().pow(2) * live).sum()
                    attention_stats["hidden"] = (hidden_states.float().pow(2) * live).sum()

        return hidden_states + delta


def build_hidden_correction(config) -> Optional[nn.Module]:
    """Build the hidden-states correction module, or ``None`` if disabled.

    The previous-token embedding dim equals the draft ``hidden_size`` (the
    drafter reuses the target token embedding). The SwiGLU intermediate width
    defaults to ``hidden_size`` unless ``hidden_correction_intermediate_size``
    is set.
    """
    if not bool(getattr(config, "enable_hidden_correction", False)):
        return None

    hidden_size = int(config.hidden_size)
    intermediate = getattr(config, "hidden_correction_intermediate_size", None)
    intermediate = int(intermediate) if intermediate else hidden_size
    attention = None
    if bool(getattr(config, "attentive_correction", False)):
        if getattr(config, "attention_type", None) == "dsv41_mla":
            from angelspec.models.draft.adapters.dsv41_attentive_correction import (
                DSV41AttentiveCorrection as AttentiveCorrection,
            )
        else:
            from angelspec.models.heads.attentive_correction import AttentiveCorrection

        attention = AttentiveCorrection(config)
    return HiddenStatesCorrection(
        hidden_size=hidden_size,
        embed_size=hidden_size,
        intermediate_size=intermediate,
        rms_norm_eps=getattr(config, "rms_norm_eps", 1e-6),
        attention=attention,
    )


class LogitCorrection(nn.Module):
    """Condition a low-rank logit update on the previous token.

    Only the update depends on that token, so serving can reuse the base logits.
    """

    def __init__(
        self,
        hidden_size: int,
        embed_size: int,
        intermediate_size: int,
        rank: int,
        vocab_size: int,
        rms_norm_eps: float = 1e-6,
        num_slots: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_size = int(embed_size)
        self.intermediate_size = int(intermediate_size)
        self.rank = int(rank)
        self.vocab_size = int(vocab_size)
        self.num_slots = None if num_slots is None else int(num_slots)

        self.hidden_norm = DFlashRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.embed_norm = DFlashRMSNorm(self.embed_size, eps=rms_norm_eps)
        # Serving splits both projections at hidden_size.
        in_features = self.hidden_size + self.embed_size
        self.gate_proj = nn.Linear(in_features, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(in_features, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.rank, bias=False)
        self.out_proj = nn.Linear(self.rank, self.vocab_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        if self.num_slots is not None:
            self.slot_scale = nn.Parameter(torch.ones(self.num_slots))
        else:
            self.register_parameter("slot_scale", None)

    def low_rank(
        self,
        hidden_states: torch.Tensor,
        prev_token_embeds: torch.Tensor,
        slot_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return slot-scaled features of shape ``[..., rank]``."""
        h_norm = self.hidden_norm(hidden_states)
        e_norm = self.embed_norm(prev_token_embeds.to(hidden_states.dtype))
        gate_in = torch.cat([h_norm, e_norm], dim=-1)
        low = self.down_proj(F.silu(self.gate_proj(gate_in)) * self.up_proj(gate_in))
        if self.slot_scale is not None:
            if slot_ids is None:
                raise ValueError("a LogitCorrection with slot_scale needs slot_ids")
            low = low * self.slot_scale[slot_ids].unsqueeze(-1).to(low.dtype)
        return low

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_embeds: torch.Tensor,
        slot_ids: Optional[torch.Tensor] = None,
        return_low_rank: bool = False,
    ):
        """Add the correction and optionally return the confidence head's input features."""
        low = self.low_rank(hidden_states, prev_token_embeds, slot_ids)
        weight = self.out_proj.weight.to(logits.dtype)
        flat = torch.addmm(
            logits.reshape(-1, logits.shape[-1]),
            low.reshape(-1, self.rank).to(logits.dtype),
            weight.t(),
        )
        out = flat.view(logits.shape)
        if return_low_rank:
            return out, low
        return out


@torch.no_grad()
def factorize_hidden_correction_readout(
    lm_head_weight: torch.Tensor,
    down_weight: torch.Tensor,
    rank: int,
    balanced: bool = True,
    vocab_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a truncated SVD without materializing ``lm_head_weight @ down_weight``.

    Return ``(down_proj, out_proj, spectrum)``. The balanced form splits each retained
    singular value evenly between the two factors.
    """
    device = lm_head_weight.device
    down = down_weight.to(device=device, dtype=torch.float64)
    intermediate = down.shape[1]
    if not 1 <= rank <= intermediate:
        raise ValueError(f"rank must be in [1, {intermediate}], got {rank}")
    hidden = lm_head_weight.shape[1]
    gram = torch.zeros(hidden, hidden, dtype=torch.float64, device=device)
    for start in range(0, lm_head_weight.shape[0], vocab_chunk):
        rows = lm_head_weight[start : start + vocab_chunk].to(torch.float64)
        gram += rows.t() @ rows
    readout_gram = down.t() @ gram @ down
    eigvals, eigvecs = torch.linalg.eigh(readout_gram)
    spectrum = eigvals.flip(0).clamp(min=0.0).sqrt()
    basis = eigvecs.flip(1)[:, :rank]  # V_r, [intermediate, rank]
    sigma = spectrum[:rank]
    projected = (down @ basis).to(torch.float32)
    out_proj = torch.cat(
        [
            lm_head_weight[start : start + vocab_chunk].float() @ projected
            for start in range(0, lm_head_weight.shape[0], vocab_chunk)
        ]
    )  # U_r Σ_r
    down_proj = basis.t()
    if balanced:
        root = sigma.sqrt()
        down_proj = down_proj * root.unsqueeze(-1)
        out_proj = out_proj / root.to(torch.float32).clamp(min=1e-12)
    return down_proj.to(torch.float32), out_proj, spectrum.to(torch.float32)


def build_logit_correction(config) -> Optional[nn.Module]:
    if not bool(getattr(config, "enable_logit_correction", False)):
        return None
    hidden_size = int(config.hidden_size)
    intermediate = getattr(config, "logit_correction_intermediate_size", None)
    return LogitCorrection(
        hidden_size=hidden_size,
        embed_size=hidden_size,
        intermediate_size=int(intermediate) if intermediate else hidden_size,
        rank=int(config.logit_correction_rank),
        vocab_size=int(config.vocab_size),
        rms_norm_eps=getattr(config, "rms_norm_eps", 1e-6),
        num_slots=getattr(config, "logit_correction_num_slots", None),
    )
