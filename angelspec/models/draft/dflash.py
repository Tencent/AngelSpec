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

"""DFlash draft model: block-diffusion drafter with dual-source KV injection.

Architecture overview:
  - W_proj projects concatenated multi-layer target hidden states into context features
  - Each decoder layer uses dual-source KV: context KV (from target) + draft KV (from draft)
  - Bidirectional attention within each block; no inter-block attention
  - Shared embedding and LM head from target model (frozen)
  - Optional TreeFlash hidden-states correction before the LM head
    (``enable_hidden_correction``), applied by the training wrapper; with
    ``attentive_correction`` it also reads a draft layer's context again, its query
    knowing the previous token (see :mod:`angelspec.models.heads.attentive_correction`), optionally
    to the top-k uncorrected logits only (``enable_hidden_correction_topk``)
  - Alternatively, low-rank correction after the LM head (``enable_logit_correction``)
  - Optional path selector reranking the unary top-k (``enable_path_selector``,
    see :mod:`angelspec.models.heads.path_selector`), also driven by the wrapper
  - Optional MTP fusion of the target's final hidden at the last accepted token into
    the block input (``mtp_fusion``, see :class:`MTPFusion`), also added by the wrapper
  - ``layer_arch`` picks the decoder-layer body; ``draft_mlp_type`` picks its
    dense SwiGLU or target-style full MoE FFN, and ``attention_type`` its attention
    block from :mod:`angelspec.models.draft.attention_registry` (GQA, hy4's gated MLA +
    DSA indexer, DeepSeek-V4.1's or GLM-5.3's MLA)
"""

import json
import os
import re
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel

from angelspec.models.draft.adapters.dsv41_mhc import hc_mixes, hc_post, hc_pre
from angelspec.models.draft.attention_registry import build_draft_attention

# Re-export the config, layout helpers and constants for existing callers.
from angelspec.models.draft.dflash_config import (  # noqa: F401
    _TARGET_MLA_TYPES,
    DFLASH_BACKBONE_MODEL_TYPES,
    DRAFT_MLP_TYPES,
    DSA_BACKENDS,
    INDEXER_TYPES,
    KERNEL_FREE_DSA_BACKENDS,
    KERNEL_FREE_DSA_TYPES,
    LAYER_ARCHES,
    MTP_FUSION_INITS,
    MTP_FUSION_MODES,
    TARGET_MLA_ROPE_DIMS,
    DFlashConfig,
    build_target_layer_ids,
    target_layers_per_draft_layer,
    windows_per_draft_layer,
)
from angelspec.models.draft.dflash_norm import DFlashRMSNorm
from angelspec.models.heads.path_selector import build_path_selector
from angelspec.models.heads.serial import (  # noqa: F401 - historical head exports
    HiddenStatesCorrection,
    LogitCorrection,
    build_hidden_correction,
    build_logit_correction,
    factorize_hidden_correction_readout,
)
from angelspec.models.ops.attention.masks import block_mask_sdpa
from angelspec.models.ops.ulysses import all_gather_seq
from angelspec.utils.distributed import get_sp_ulysses_group
from angelspec.utils.logging import logger

# One-shot USP attention proof log (shared across layers / ranks via class flag).
_USP_ATTN_LOGGED = False


class DFlashRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 32768, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # +20 buffer avoids cache rebuild if sequences slightly exceed the configured limit.
        self._set_cos_sin_cache(max_position_embeddings + 20, self.inv_freq.device, torch.float32)

    def _apply(self, fn, recurse=True):
        # A model-wide .to(bfloat16) must not round the frequencies: a longer
        # sequence rebuilds the table from them, and bf16 positions and angles are
        # wrong past a few hundred tokens.
        inv_freq = self.inv_freq
        super()._apply(fn, recurse)
        if not inv_freq.is_meta:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len and seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# NOTE: Not called in DFlashAttention.forward() (RoPE is applied inline there),
# but kept as a standard utility.
def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.squeeze(1).squeeze(0)
    sin = sin.squeeze(1).squeeze(0)
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class DFlashAttention(nn.Module):
    """Dual-source KV attention for DFlash.

    K/V come from two sources concatenated along the sequence dimension:
      1. Context KV: projected from target model's context features (via shared W_k/W_v)
      2. Draft KV: projected from draft model's own hidden states (via same W_k/W_v)

    Q comes only from the draft model's hidden states.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.max_position_embeddings = getattr(config, "max_position_embeddings", 32768)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Q-norm and K-norm (Qwen3 architecture requirement)
        self.q_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=getattr(config, "rope_theta", 10000.0),
        )
        # Lazy USP group (resolved on first USP forward after init_usp_groups).
        self._usp_group = None
        self._usp_size = 1
        self._usp_rank = 0

    def _ensure_usp(self) -> None:
        if self._usp_group is None:
            self._usp_group = get_sp_ulysses_group()
            if self._usp_group is not None:
                self._usp_size = dist.get_world_size(self._usp_group)
                self._usp_rank = dist.get_rank(self._usp_group)
            else:
                self._usp_size = 1
                self._usp_rank = 0

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        full_ctx_len: Optional[int] = None,
        sparse_kv_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with dual-source KV.

        Args:
            draft_hidden: [B, draft_len, D] — hidden states of draft tokens
            context_hidden: [B, ctx_len, D] — context features from target
                (local seq shard under USP; ``full_ctx_len`` is the global length)
            draft_position_ids: [B, draft_len] — position IDs for draft tokens
            context_position_ids: [B, ctx_len] — position IDs for context tokens
            block_mask: FlexAttention BlockMask for block-causal attention
            full_ctx_len: global context length under USP (None => non-USP)
            sparse_kv_indices: must be None; only hy4's MLA has a kernel that reads keys
                from index lists.
        """
        if sparse_kv_indices is not None:
            raise ValueError(
                "GQA attends through flex and its block_mask; sparse_kv_indices is for "
                "hy4 MLA on a DSA kernel backend"
            )
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]
        usp = full_ctx_len is not None and full_ctx_len != ctx_len
        if usp:
            self._ensure_usp()
            usp = self._usp_size > 1
            if usp and full_ctx_len != ctx_len * self._usp_size:
                raise ValueError(
                    f"USP context shard mismatch: local={ctx_len}, "
                    f"full_ctx_len={full_ctx_len}, sp={self._usp_size}"
                )

        # Q only from draft
        q = self.q_proj(draft_hidden)
        q = q.view(bsz, draft_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [B, num_heads, draft_len, head_dim]

        # K/V from both context and draft (shared projections)
        k_ctx = self.k_proj(context_hidden)
        v_ctx = self.v_proj(context_hidden)
        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)

        if usp:
            # Context is seq-sharded for memory; draft (anchor-strided) differs per
            # rank, so we cannot Ulysses-head-shard draft Q. Instead: RoPE on the
            # local context shard, all-gather context K/V along seq, then the same
            # GQA flex path as non-USP. Peak attention KV matches a full forward,
            # but the multi-layer target hidden states stay S/sp resident.
            k_ctx = self.k_norm(k_ctx.view(bsz, ctx_len, self.num_kv_heads, self.head_dim))
            k_ctx = k_ctx.transpose(1, 2)
            v_ctx = v_ctx.view(bsz, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k_draft = self.k_norm(
                k_draft.view(bsz, draft_len, self.num_kv_heads, self.head_dim)
            ).transpose(1, 2)
            v_draft = v_draft.view(bsz, draft_len, self.num_kv_heads, self.head_dim).transpose(
                1, 2
            )

            rope_len = max(
                int(full_ctx_len),
                int(draft_position_ids.max().item()) + 1 if draft_position_ids.numel() else 1,
                int(context_position_ids.max().item()) + 1 if context_position_ids.numel() else 1,
            )
            cos, sin = self.rotary_emb(q, seq_len=rope_len)
            cos = cos.to(q.device)
            sin = sin.to(q.device)
            cos_s = cos.squeeze(1).squeeze(0)
            sin_s = sin.squeeze(1).squeeze(0)
            q = (q * cos_s[draft_position_ids].unsqueeze(1)) + (
                _rotate_half(q) * sin_s[draft_position_ids].unsqueeze(1)
            )
            k_ctx = (k_ctx * cos_s[context_position_ids].unsqueeze(1)) + (
                _rotate_half(k_ctx) * sin_s[context_position_ids].unsqueeze(1)
            )
            k_draft = (k_draft * cos_s[draft_position_ids].unsqueeze(1)) + (
                _rotate_half(k_draft) * sin_s[draft_position_ids].unsqueeze(1)
            )

            k_local_len = k_ctx.shape[2]
            k_ctx = all_gather_seq(k_ctx, self._usp_group)
            v_ctx = all_gather_seq(v_ctx, self._usp_group)
            global _USP_ATTN_LOGGED
            if not _USP_ATTN_LOGGED and dist.get_rank() == 0:
                _USP_ATTN_LOGGED = True
                logger.info(
                    f"[USP] attention gather: sp_rank={self._usp_rank}/{self._usp_size} "
                    f"ctx_kv local_seq={k_local_len} -> gathered_seq={k_ctx.shape[2]} "
                    f"draft_kv_local_seq={k_draft.shape[2]} "
                    f"q_heads={q.shape[1]} (draft Q stays local; context seq-sharded)"
                )

            k = torch.cat([k_ctx, k_draft], dim=2)
            v = torch.cat([v_ctx, v_draft], dim=2)

            if block_mask is not None and q.is_cuda:
                from angelspec.models.ops.attention.flex import (
                    compile_friendly_flex_attention,
                )

                attn_output = compile_friendly_flex_attention(
                    query=q,
                    key=k,
                    value=v,
                    block_mask=block_mask,
                    enable_gqa=True,
                )
            else:
                k = _repeat_kv(k, self.num_kv_groups)
                v = _repeat_kv(v, self.num_kv_groups)
                attn_output = block_mask_sdpa(q, k, v, block_mask, is_causal=False, dropout_p=0.0)
        else:
            # Concatenate K and V along sequence dimension BEFORE normalization
            # Concat → K-norm → RoPE
            k = torch.cat([k_ctx, k_draft], dim=1)  # [B, ctx+draft, kv_dim]
            v = torch.cat([v_ctx, v_draft], dim=1)

            total_len = ctx_len + draft_len
            k = k.view(bsz, total_len, self.num_kv_heads, self.head_dim)
            k = self.k_norm(k).transpose(1, 2)  # [B, num_kv_heads, ctx+draft, head_dim]
            v = v.view(bsz, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            # RoPE with concatenated position IDs (context + draft)
            full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
            cos, sin = self.rotary_emb(q, seq_len=total_len)
            cos = cos.to(q.device)
            sin = sin.to(q.device)

            # Apply RoPE to Q (using draft positions only — last draft_len of full_position_ids)
            cos_q = cos.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
            sin_q = sin.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
            q = (q * cos_q) + (_rotate_half(q) * sin_q)

            # Apply RoPE to K (using full concatenated positions)
            cos_k = cos.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
            sin_k = sin.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
            k = (k * cos_k) + (_rotate_half(k) * sin_k)

            if block_mask is not None and q.is_cuda:
                from angelspec.models.ops.attention.flex import (
                    compile_friendly_flex_attention,
                )

                # Use enable_gqa=True to let FlexAttention handle GQA internally
                # instead of materializing expanded KV via _repeat_kv
                attn_output = compile_friendly_flex_attention(
                    query=q,
                    key=k,
                    value=v,
                    block_mask=block_mask,
                    enable_gqa=True,
                )
            else:
                k = _repeat_kv(k, self.num_kv_groups)
                v = _repeat_kv(v, self.num_kv_groups)
                attn_output = block_mask_sdpa(q, k, v, block_mask, is_causal=False, dropout_p=0.0)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, draft_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class DFlashMLP(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def build_gqa_attention(config: PretrainedConfig, layer_idx: int) -> nn.Module:
    return DFlashAttention(config)


def build_dflash_self_attn(config: PretrainedConfig, layer_idx: int) -> nn.Module:
    """Attention block for one dense decoder layer, per ``config.attention_type``."""
    return build_draft_attention(config, layer_idx)


class DFlashDecoderLayer(nn.Module):
    """Single transformer decoder layer for DFlash draft model.

    ``config.attention_type`` picks the attention block from ``attention_registry`` —
    DFlash's GQA (default) or a target family's MLA — so the dense body is not tied to
    GQA. ``self_attn`` can be passed in instead,
    which is how the drafter hands out DSA indexers shared across layers (hy4's
    ``indexer_types``).
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int = 0,
        self_attn: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        if self_attn is None:
            self_attn = build_dflash_self_attn(config, self.layer_idx)
        self.self_attn = self_attn
        if getattr(config, "draft_mlp_type", "dense") == "moe":
            from angelspec.models.draft.mtp import Hy3MoE

            self.mlp = Hy3MoE(config)
            if self.mlp.aux_free_bias_update:
                # The drafter is cast to bf16, too coarse for the controller's steps; they
                # go through the optimizer's fp32 master (BF16Optimizer.add_to_parameter),
                # which only holds trainable parameters. It never receives a gradient.
                self.mlp.expert_bias.requires_grad_(True)
        else:
            self.mlp = DFlashMLP(config)
        self.input_layernorm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hc_mult = int(getattr(config, "hc_mult", 1))
        if self.hc_mult > 1:
            self.hc_sinkhorn_iters = int(config.hc_sinkhorn_iters)
            self.hc_eps = float(config.hc_eps)
            self.hc_norm_eps = float(config.rms_norm_eps)
            mix, width = (2 + self.hc_mult) * self.hc_mult, self.hc_mult * config.hidden_size
            # Named as the target checkpoint's layers.<L>.hc_*, which they start from.
            self.hc_attn_fn = nn.Parameter(torch.zeros(mix, width))
            self.hc_ffn_fn = nn.Parameter(torch.zeros(mix, width))
            self.hc_attn_base = nn.Parameter(torch.zeros(mix))
            self.hc_ffn_base = nn.Parameter(torch.zeros(mix))
            self.hc_attn_scale = nn.Parameter(torch.zeros(3))
            self.hc_ffn_scale = nn.Parameter(torch.zeros(3))

    def _hc_mixes(self, h: torch.Tensor, kind: str):
        return hc_mixes(
            h,
            getattr(self, f"hc_{kind}_fn"),
            getattr(self, f"hc_{kind}_scale"),
            getattr(self, f"hc_{kind}_base"),
            iters=self.hc_sinkhorn_iters,
            eps=self.hc_eps,
            norm_eps=self.hc_norm_eps,
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        full_ctx_len: Optional[int] = None,
        sparse_kv_indices: Optional[torch.Tensor] = None,
        context_latent: Optional[torch.Tensor] = None,
        return_context_latent: bool = False,
        collapsed: Optional[torch.Tensor] = None,
    ):
        """With ``hc_mult`` > 1, ``draft_hidden`` holds ``[B, L, hc, D]`` mHC copies and
        ``collapsed`` this layer's attention input; ``return_context_latent`` is hy4 MLA only."""
        # Only the TARGET_MLA_ROPE_DIMS attention blocks take context_latent.
        latent_kwargs = {} if context_latent is None else {"context_latent": context_latent}
        if return_context_latent:
            latent_kwargs["return_context_latent"] = True
        attention_kwargs = dict(
            context_hidden=context_hidden,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            full_ctx_len=full_ctx_len,
            sparse_kv_indices=sparse_kv_indices,
            **latent_kwargs,
        )
        if self.hc_mult > 1:
            residual = draft_hidden
            attn_pre, attn_post, attn_comb = self._hc_mixes(residual, "attn")
            out = self.self_attn(draft_hidden=self.input_layernorm(collapsed), **attention_kwargs)
            hidden = hc_post(out, residual, attn_post, attn_comb)
            ffn_pre, ffn_post, ffn_comb = self._hc_mixes(hidden, "ffn")
            out = self.mlp(self.post_attention_layernorm(hc_pre(hidden, attn_pre)))
            hidden = hc_post(out, hidden, ffn_post, ffn_comb)
            return hidden, hc_pre(hidden, ffn_pre)

        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)
        draft_hidden = self.self_attn(draft_hidden=draft_hidden, **attention_kwargs)
        if return_context_latent:
            draft_hidden, projected_latent = draft_hidden
        draft_hidden = residual + draft_hidden

        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        draft_hidden = self.mlp(draft_hidden)
        draft_hidden = residual + draft_hidden

        return (draft_hidden, projected_latent) if return_context_latent else draft_hidden


# A ``draft_mlp_type="moe"`` layer's MoE in two layouts: fused, as Hy3MoE trains it
# (mlp.experts_{gate,up,down}_proj.weight [E, in, out]), and per expert, as the released
# GLM-5.3-Flash DFly2 checkpoint stores it (mlp.experts.<e>.{gate,up,down}_proj.weight
# [out, in]). The router, expert bias and shared expert are renamed along with them.
_FUSED_EXPERTS_KEY = re.compile(r"^((?:.*\.)?mlp\.)experts_(gate|up|down)_proj\.weight$")
_PER_EXPERT_KEY = re.compile(r"^((?:.*\.)?mlp\.)experts\.(\d+)\.(gate|up|down)_proj\.weight$")
_MLP_KEY = re.compile(r"^((?:.*\.)?mlp\.)(.+)$")
_MOE_RENAMES = (  # (fused, per expert), under the same mlp. prefix
    ("router.gate.weight", "gate.weight"),
    ("expert_bias", "gate.e_score_correction_bias"),
    ("shared_mlp.", "shared_experts."),
)


def _rename_moe_key(key: str, moe_prefixes, renames) -> str:
    match = _MLP_KEY.match(key)
    if match is None or match.group(1) not in moe_prefixes:
        return key
    prefix, name = match.groups()
    for old, new in renames:
        if name == old or (old.endswith(".") and name.startswith(old)):
            return prefix + new + name[len(old) :]
    return key


def split_moe_experts(state_dict: dict) -> dict:
    """Fused MoE layers -> per expert; ``fuse_moe_experts`` undoes it. Other keys pass."""
    prefixes = {m.group(1) for m in map(_FUSED_EXPERTS_KEY.match, state_dict) if m}
    out = {}
    for key, value in state_dict.items():
        match = _FUSED_EXPERTS_KEY.match(key)
        if match is None:
            out[_rename_moe_key(key, prefixes, _MOE_RENAMES)] = value
            continue
        prefix, proj = match.groups()
        for expert, weight in enumerate(value):
            out[f"{prefix}experts.{expert}.{proj}_proj.weight"] = weight.t().contiguous()
    return out


def fuse_moe_experts(state_dict: dict) -> dict:
    """Per-expert MoE layers -> fused, so the released checkpoint loads into the drafter."""
    experts = {}
    out = {}
    for key, value in state_dict.items():
        match = _PER_EXPERT_KEY.match(key)
        if match is None:
            continue
        prefix, expert, proj = match.groups()
        experts.setdefault((prefix, proj), {})[int(expert)] = value
    prefixes = {prefix for prefix, _ in experts}
    renames = [(new, old) for old, new in _MOE_RENAMES]
    for key, value in state_dict.items():
        if _PER_EXPERT_KEY.match(key) is None:
            out[_rename_moe_key(key, prefixes, renames)] = value
    for (prefix, proj), weights in experts.items():
        if sorted(weights) != list(range(len(weights))):
            raise ValueError(
                f"{prefix}experts.<e>.{proj}_proj has experts {sorted(weights)}, "
                f"not 0..{len(weights) - 1}"
            )
        out[f"{prefix}experts_{proj}_proj.weight"] = torch.stack(
            [weights[e].t() for e in range(len(weights))]
        )
    return out


class MTPFusion(nn.Module):
    """Project the anchor embedding and normalized target hidden at anchor - 1 once.

    ``fuse012`` gates the projection independently at slots 0, 1 and 2.
    ``broadcast`` shares one gate across all mask slots.
    """

    def __init__(self, hidden_size: int, mode: str, rms_norm_eps: float = 1e-6):
        super().__init__()
        if mode not in MTP_FUSION_MODES:
            raise ValueError(f"mode must be one of {MTP_FUSION_MODES}, got {mode!r}")
        self.mode = mode
        self.gate_slot = 1 if mode == "slot1" else 0
        self.enorm = DFlashRMSNorm(hidden_size, eps=rms_norm_eps)
        self.hnorm = DFlashRMSNorm(hidden_size, eps=rms_norm_eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        # Keep gates 1-D so AdamW handles them instead of Muon.
        self.gate = nn.Parameter(torch.zeros(hidden_size))
        self.mask_gate = nn.Parameter(torch.zeros(hidden_size)) if mode == "broadcast" else None
        self.gate1 = nn.Parameter(torch.zeros(hidden_size)) if mode == "fuse012" else None
        self.gate2 = nn.Parameter(torch.zeros(hidden_size)) if mode == "fuse012" else None

    def fuse(self, anchor_embeds: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        return self.eh_proj(
            torch.cat(
                [self.enorm(anchor_embeds), self.hnorm(prev_hidden.to(anchor_embeds.dtype))],
                dim=-1,
            )
        )

    def slot_gates(self, block_size: int) -> torch.Tensor:
        """``[block_size, D]``: each block slot's gate, 0 where nothing is added."""
        if self.mask_gate is not None:
            return torch.cat([self.gate[None], self.mask_gate[None].expand(block_size - 1, -1)])
        if self.mode == "fuse012" and block_size < 3:
            raise ValueError("mtp_fusion='fuse012' requires a block of at least 3 slots")
        gates = [torch.zeros_like(self.gate)] * block_size
        gates[self.gate_slot] = self.gate
        if self.mode == "fuse012":
            gates[1], gates[2] = self.gate1, self.gate2
        return torch.stack(gates)

    def forward(
        self, anchor_embeds: torch.Tensor, prev_hidden: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        """``[..., block_size, D]``: what to add to each block's input."""
        fused = self.fuse(anchor_embeds, prev_hidden)
        return self.slot_gates(block_size).to(fused.dtype) * fused.unsqueeze(-2)


def build_mtp_fusion(config) -> Optional[nn.Module]:
    """Build the MTP fusion (``mtp_fusion``), or ``None`` if disabled."""
    mode = getattr(config, "mtp_fusion", None)
    if mode is None:
        return None
    return MTPFusion(
        hidden_size=int(config.hidden_size),
        mode=mode,
        rms_norm_eps=getattr(config, "rms_norm_eps", 1e-6),
    )


def build_draft_layers(config, num_layers: int) -> Tuple[nn.ModuleList, Optional[nn.ModuleList]]:
    """Decoder layers for ``config.layer_arch``, plus any shared DSA indexers.

    Returns ``(layers, indexers)``. ``indexers`` is ``None`` unless a DSA schedule
    shares them: those are the indexers hy4's ``indexer_types`` schedule shares
    between layers, for the *drafter* to own rather than the layer that opens
    them — ``DFlashTrainer`` shards each decoder layer as its own FSDP unit, so
    an indexer living in layer 0 is resharded before a borrowing layer can read
    it. Owned at the root it belongs to the root FSDP unit, which stays
    unsharded for the whole step. ``None`` when no layer shares (each owns its
    own, in place). See :func:`~.adapters.hy4_mla.build_hy4_self_attns`.

    Every body keeps the dual-source KV contract (draft Q, ``context ++ draft``
    K/V), so the context wiring above it is free to be DFlash's, DFlare's or
    DFly's.
    """
    # Every layer builds its own attention block in place, which is what keeps a
    # GQA config's init unchanged: the MLA path below goes through
    # build_hy4_self_attns to get indexer sharing, and that constructs all the
    # attentions up front, drawing from the RNG in a different order.
    if str(getattr(config, "attention_type", "gqa")) != "mla":
        layers = nn.ModuleList([DFlashDecoderLayer(config, i) for i in range(num_layers)])
        return layers, None

    from angelspec.models.draft.adapters.hy4_mla import build_hy4_self_attns

    self_attns, shared_indexers = build_hy4_self_attns(config, num_layers)
    layers = nn.ModuleList(
        [DFlashDecoderLayer(config, i, self_attn=self_attns[i]) for i in range(num_layers)]
    )
    return layers, shared_indexers


class DFlashDraftModel(PreTrainedModel):
    """DFlash draft model with dual-source KV injection.

    Trainable parameters:
      - W_proj: Linear(num_target_layers * target_hidden_size, hidden_size)
      - proj_norm: RMSNorm after projection (neither built with ``target_kv_layers``)
      - N decoder layers (each with attention + FFN), per ``layer_arch``
      - hidden_correction: TreeFlash correction head, only with
        ``enable_hidden_correction`` (applied before the LM head by the
        ``DFlashModel`` training wrapper)
      - logit_correction: optional low-rank update after the LM head
      - path_selector: predecessor-conditioned top-k reranker, only with
        ``enable_path_selector`` (also driven by the training wrapper, which
        supplies the unary logits it reranks)
      - mtp_fusion: the target MTP layer's input fusion, only with ``mtp_fusion``
        (added to the block input by the training wrapper, which holds the anchors
        and the target's final hidden states)

    Frozen (from target):
      - embed_tokens: token embedding
      - LM head is external (loaded separately in trainer)
    """

    config_class = DFlashConfig

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.layer_arch = str(getattr(config, "layer_arch", "dflash"))

        num_target_layers = getattr(config, "num_target_layers", 5)
        self.num_target_layers = num_target_layers
        self.mask_token_id = getattr(config, "mask_token_id", 151669)

        # Target layer IDs for hidden state extraction
        target_num_hidden = getattr(config, "target_num_hidden_layers", 36)
        self.target_layer_ids = getattr(config, "target_layer_ids", None)
        if self.target_layer_ids is None:
            self.target_layer_ids = build_target_layer_ids(num_target_layers, target_num_hidden)

        self._init_backbone(config)

    def _build_context_projection(self, config) -> Optional[nn.Linear]:
        # A drafter reading the target's own latents must not register an unused FC.
        if getattr(config, "target_kv_layers", None) is not None:
            return None
        width = getattr(config, "target_hidden_size", config.hidden_size)
        return nn.Linear(self.num_target_layers * width, self.hidden_size, bias=False)

    def _init_backbone(self, config) -> None:
        """Variants with per-layer context can change wiring and registration order."""
        projection = self._build_context_projection(config)
        if projection is not None:
            self.context_proj = projection
            self.context_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self._init_decoder_and_heads(config)

    def _init_decoder_and_heads(self, config) -> None:
        # Token embedding (shared from target, frozen)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.layers, self.indexers = self._build_layers(config)
        self._context_kv_sources = getattr(config, "context_kv_source_layers", None)
        # Layers whose context latent later layers read; they hand it on as they project it.
        self._context_kv_lenders = {
            source
            for index, source in enumerate(self._context_kv_sources or [])
            if source != index
        }

        self.final_norm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._init_prediction_heads(config)

    def _init_prediction_heads(self, config) -> None:
        """Build the shared heads first; subclasses can append heads at the root."""
        # The training wrapper applies the selected correction around the LM head.
        self.hidden_correction = build_hidden_correction(config)
        self.logit_correction = build_logit_correction(config)

        # Path selector; ``None`` unless enabled. Like the correction above it is
        # driven by the training wrapper (it needs the unary logits), not forward().
        self.path_selector = build_path_selector(config)

        # MTP fusion; ``None`` unless enabled. The training wrapper adds it to the block
        # input (see DFlashModel._draft_backbone), not forward().
        self.mtp_fusion = build_mtp_fusion(config)

    def _build_layers(self, config) -> Tuple[nn.ModuleList, Optional[nn.ModuleList]]:
        """Decoder layers + shared DSA indexers. Subclass seam.

        Called once from ``__init__``, so a subclass swaps the layer stack instead
        of building and discarding one.
        """
        return build_draft_layers(config, self.num_layers)

    def extract_context_feature(self, all_hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Extract and project context features from target hidden states.

        Args:
            all_hidden_states: list of [B, seq_len, D] tensors from target layers

        Returns:
            context_feature: [B, seq_len, hidden_size]
        """
        concatenated = torch.cat(all_hidden_states, dim=-1).to(self.context_proj.weight.dtype)
        projected = self.context_proj(concatenated)
        return self.context_norm(projected)

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: Optional[torch.Tensor],
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        noise_embedding: Optional[torch.Tensor] = None,
        full_ctx_len: Optional[int] = None,
        sparse_kv_indices: Optional[torch.Tensor] = None,
        context_latents: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Forward pass through draft model.

        Args:
            draft_input_ids: [B, draft_len] — token IDs (anchor + MASK tokens).
                Ignored if noise_embedding is provided.
            context_feature: [B, ctx_len, D] — projected context from target
                (local seq shard under USP when ``full_ctx_len`` is set); ``None``
                with ``context_latents``
            draft_position_ids: [B, draft_len]
            context_position_ids: [B, ctx_len]
            block_mask: FlexAttention BlockMask, or a list with one per layer
            noise_embedding: [B, draft_len, D] — pre-computed embeddings (from training wrapper)
            full_ctx_len: global context length for USP Ulysses attention
            sparse_kv_indices: [B, draft_len, K] int32 — the keys each draft token may
                read, as indices into ``[context | draft]`` (``-1`` unused), or a list
                with one per layer. Replaces ``block_mask`` (then None) when every
                layer runs the TileLang sparse kernel; see
                ``_create_dflash_sparse_kv_indices``.
            context_latents: one ``[B, ctx_len, kv_lora_rank + qk_rope_head_dim]``
                context latent per layer, in place of the ones each layer projects
                from ``context_feature`` (``target_kv_layers``)

        Returns:
            hidden_states: [B, draft_len, D] — pre-norm hidden states
        """
        if noise_embedding is not None:
            draft_hidden = noise_embedding
        else:
            draft_hidden = self.embed_tokens(draft_input_ids)
        if context_feature is not None:
            draft_hidden = draft_hidden.to(context_feature.dtype)

        lent_latents = {}
        hc_mult = int(getattr(self.config, "hc_mult", 1))
        if hc_mult > 1:
            # Equal copies at first, so the first attention reads the block input as is.
            hc_kwargs = {"collapsed": draft_hidden}
            draft_hidden = draft_hidden.unsqueeze(2).repeat(1, 1, hc_mult, 1)
        for index, layer in enumerate(self.layers):
            layer_kwargs = {}
            if context_latents is not None:
                layer_kwargs["context_latent"] = context_latents[index]
            elif index in self._context_kv_lenders:
                layer_kwargs["return_context_latent"] = True
            elif self._context_kv_sources is not None and self._context_kv_sources[index] != index:
                layer_kwargs["context_latent"] = lent_latents[self._context_kv_sources[index]]
            if hc_mult > 1:
                layer_kwargs.update(hc_kwargs)
            out = layer(
                draft_hidden=draft_hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask[index] if isinstance(block_mask, list) else block_mask,
                full_ctx_len=full_ctx_len,
                sparse_kv_indices=(
                    sparse_kv_indices[index]
                    if isinstance(sparse_kv_indices, list)
                    else sparse_kv_indices
                ),
                **layer_kwargs,
            )
            if hc_mult > 1:
                draft_hidden, hc_kwargs["collapsed"] = out
            elif index in self._context_kv_lenders:
                draft_hidden, lent_latents[index] = out
            else:
                draft_hidden = out
        if hc_mult > 1:
            # The last layer collapsed the copies with its FFN's mixes.
            draft_hidden = hc_kwargs["collapsed"]

        # This opt-in cache also predates the dedicated head mixin: callers can
        # request it on a plain DFlash backbone without constructing a head.
        if getattr(self.config, "confidence_on_prenorm_hidden", False):
            self.confidence_hidden = draft_hidden
        return self._finalize_hidden(draft_hidden)

    def _finalize_hidden(self, draft_hidden: torch.Tensor) -> torch.Tensor:
        """Let variants consume the decoder result before the shared final norm."""
        return self.final_norm(draft_hidden)

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        """Load embedding weights from target model checkpoint."""
        if os.path.exists(model_path):
            glob_path = os.path.join(model_path, "*.index.json")
            import glob as glob_mod

            index_json_path = glob_mod.glob(glob_path)

            if len(index_json_path) == 0:
                safetensors_path = os.path.join(model_path, "model.safetensors")
                if os.path.exists(safetensors_path):
                    with safe_open(safetensors_path, framework="pt") as f:
                        self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
                    return
                pytorch_model_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(pytorch_model_path):
                    state_dict = torch.load(
                        pytorch_model_path, map_location="cpu", weights_only=True
                    )
                    self.embed_tokens.weight.copy_(state_dict[embedding_key])
                    return
                raise FileNotFoundError(
                    f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
                )
            index_json_path = index_json_path[0]
            with open(index_json_path, "r") as f:
                index_json = json.load(f)
            ckpt_file = index_json["weight_map"][embedding_key]
            if ckpt_file.endswith(".safetensors"):
                with safe_open(os.path.join(model_path, ckpt_file), framework="pt") as f:
                    self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
            else:
                state_dict = torch.load(
                    os.path.join(model_path, ckpt_file), map_location="cpu", weights_only=True
                )
                self.embed_tokens.weight.copy_(state_dict[embedding_key])
        else:
            local_cache_path = snapshot_download(repo_id=model_path)
            self.load_embedding(local_cache_path, embedding_key)
