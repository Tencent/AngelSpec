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

"""Qwen4 attention for drafters (``attention_type="qwen4_gqa"``).

Qwen4's full-attention layers are GQA with three traits plain ``DFlashAttention``
(GQA) does not implement:

1. **Output gate** (``attn_output_gate``): ``q_proj`` is twice as wide; the second
   half gates the attention output through a sigmoid before ``o_proj``. Qwen4's
   layer-3 ``q_proj`` is ``[8192, 2048]`` = ``16 heads x 256 x 2`` for this reason.
2. **Partial RoPE**: only ``head_dim * partial_rotary_factor`` of each head rotates
   (Qwen4: 64 of 256), and positions are M-RoPE ``[B, 3, L]`` for text-only inputs
   all three sections are identical, so a 1-D position slice is exact.
3. **QSA indexer** (``self_attn.indexer``): a 4-query / 1-KV-head, 128-dim scorer
   selecting ``index_topk`` context blocks. Drafter-side this is optional: with
   ``target_index_layer`` set, the context selection comes from the target instead
   (see :mod:`angelspec.models.target.target_indexer`), which is what DFly2 does.

Why not reuse ``DFlashAttention``: its ``q_proj`` is ``num_heads * head_dim`` wide and
its rotary covers the whole head, so loading a Qwen4 checkpoint into it fails on
shape and silently rotates unrotated dims.

The dual-source KV layout (context from target + draft block tokens) is kept
identical to ``DFlashAttention`` so the same block mask and flex-attention path
work unchanged.

Checkpoint keys (Qwen4 ``layers.<L>.self_attn.*``)::

    q_proj.weight    [num_heads*head_dim*2, hidden]   # gate pre-split
    k_proj.weight    [num_kv_heads*head_dim, hidden]
    v_proj.weight    [num_kv_heads*head_dim, hidden]
    o_proj.weight    [hidden, num_heads*head_dim]
    q_norm.weight    [head_dim]                       # per-head, applied before RoPE
    k_norm.weight    [head_dim]

The q_proj split is ``[q(heads*hd); gate(heads*hd)]``: sglang's
``Qwen3_5Attention`` loads the fused tensor the same way
(``qkv`` split then gate on the trailing half), and Qwen4's own
``attn_output_gate`` head does the same.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from angelspec.models.draft.dflash import (
    _repeat_kv,
    _rotate_half,
)
from angelspec.models.draft.qwen4_hc import Qwen4GemmaRMSNorm
from angelspec.models.ops.attention_mask import block_mask_sdpa


class Qwen4PartialRotaryEmbedding(nn.Module):
    """RoPE over ``rotary_dim`` of ``head_dim``, the rest passed through.

    Qwen4 rotates 64 of 256 dims (``partial_rotary_factor=0.25``). The frequencies
    are built for ``rotary_dim`` only; ``_rotate_half`` and the cos/sin application
    are done on a narrowed last axis, so the untouched tail stays exactly as
    projected. Rotating the full head (what ``DFlashAttention`` does) would corrupt
    the 192 non-positional dims of every head.
    """

    def __init__(
        self,
        head_dim: int,
        rotary_dim: int,
        max_position_embeddings: int = 32768,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        if rotary_dim > head_dim or rotary_dim % 2:
            raise ValueError(
                f"rotary_dim must be even and <= head_dim, got {rotary_dim} / {head_dim}"
            )
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cache(self.max_position_embeddings + 20, inv_freq.device, torch.float32)

    def _set_cache(self, seq_len: int, device, dtype) -> None:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)  # [S, rotary_dim]
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)
        self._cache_len = seq_len

    def _apply(self, fn, recurse=True):
        # Like DFlashRotaryEmbedding: a model-wide .to(bf16) must not round the
        # frequencies, or a later cache rebuild computes wrong angles.
        inv_freq = self.inv_freq
        super()._apply(fn, recurse)
        if not inv_freq.is_meta:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def forward(self, seq_len: int, device=None):
        if seq_len > self._cache_len:
            self._set_cache(seq_len + 2048, device or self.inv_freq.device, torch.float32)
        cos = self.cos_cached[:seq_len].to(device) if device is not None else self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len].to(device) if device is not None else self.sin_cached[:seq_len]
        return cos, sin

    def apply(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate the leading ``rotary_dim`` of ``x``'s last axis in place-free form."""
        if self.rotary_dim == self.head_dim:
            return (x * cos) + (_rotate_half(x) * sin)
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        rot = (rot * cos) + (_rotate_half(rot) * sin)
        return torch.cat([rot, rest], dim=-1)


class Qwen4GQAAttention(nn.Module):
    """GQA attention with an output gate, partial RoPE and dual-source KV.

    Mirrors ``DFlashAttention``'s calling convention so it can drop into
    ``DFlashDecoderLayer`` via ``attention_registry``:

    ``forward(draft_hidden, context_hidden, draft_position_ids,
    context_position_ids, block_mask=...)``.

    The only behavioural differences from the GQA baseline are the q_proj split
    (query + gate) and the partial rotary; K/V, the block mask and the flex
    attention call are the same.
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(getattr(config, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.attn_output_gate = bool(getattr(config, "attn_output_gate", True))
        self.q_scale = 2 if self.attn_output_gate else 1

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim * self.q_scale, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

        # Per-head RMSNorm on Q and K, applied before RoPE. Qwen4 names these
        # q_norm / k_norm and they are head-dim sized, exactly like Qwen3 -- but
        # sglang builds them as GemmaRMSNorm, so the stored weight scales as
        # 1 + w (see Qwen4GemmaRMSNorm); DFlashRMSNorm would halve every head.
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.q_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)

        partial = float(getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_dim = int(round(self.head_dim * partial))
        if self.rotary_dim == 0:
            raise ValueError(
                f"partial_rotary_factor={partial} yields rotary_dim=0; Qwen4 rotates "
                f"{self.head_dim * 0.25:.0f} of {self.head_dim} dims"
            )
        self.rotary_emb = Qwen4PartialRotaryEmbedding(
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=int(getattr(config, "max_position_embeddings", 32768)),
            rope_theta=float(
                getattr(config, "rope_theta", None)
                or (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
            ),
        )
        self._usp_group = None
        self._usp_size = 1
        self._usp_rank = 0

    def _ensure_usp(self) -> None:
        from angelspec.utils.distributed import get_sp_ulysses_group
        import torch.distributed as dist

        if self._usp_group is None:
            self._usp_group = get_sp_ulysses_group()
            if self._usp_group is not None:
                self._usp_size = dist.get_world_size(self._usp_group)
                self._usp_rank = dist.get_rank(self._usp_group)
            else:
                self._usp_size = 1
                self._usp_rank = 0

    def _project_q(self, hidden: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``q`` ``[B, H, S, D]`` and the gate ``[B, S, H*D]`` when gated."""
        bsz = hidden.shape[0]
        q = self.q_proj(hidden).view(bsz, seq_len, self.num_heads * self.q_scale, self.head_dim)
        gate = None
        if self.attn_output_gate:
            q, gate = q.split(self.num_heads, dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, S, D]
        return q, gate

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        full_ctx_len: Optional[int] = None,
        sparse_kv_indices: Optional[torch.Tensor] = None,
        context_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend draft tokens against (context + draft) keys/values.

        ``context_kv`` ``(k, v)``, each ``[B, n_kv, L_ctx, head_dim]``, supplies the
        context half already projected and rotated — that is the KV Share path, where
        :class:`angelspec.models.target.qwen4_kv.Qwen4TargetKV` produced them from the
        target's own layer. When given, ``context_hidden`` is not read at all and may
        be ``None`` (a drafter with ``target_kv_layers`` builds no context feature):
        the context length comes from the K/V, which span the whole sequence, so this
        path is the same with and without USP. When ``context_kv`` is ``None``, K/V
        are projected from ``context_hidden`` here, as the plain GQA baseline does.
        """
        if sparse_kv_indices is not None:
            raise ValueError(
                "qwen4_gqa attends through flex and its block_mask; sparse_kv_indices "
                "is for MLA on a DSA kernel backend"
            )
        bsz, draft_len, _ = draft_hidden.shape
        if context_kv is not None:
            if context_hidden is not None:
                raise ValueError(
                    "context_kv replaces context_hidden; pass one or the other"
                )
            ctx_len = int(context_kv[0].shape[2])
            if full_ctx_len is not None and ctx_len != int(full_ctx_len):
                raise ValueError(
                    f"context_kv spans {ctx_len} positions but the context has "
                    f"{full_ctx_len}"
                )
        else:
            if context_hidden is None:
                raise ValueError("context_hidden is required when context_kv is not given")
            ctx_len = context_hidden.shape[1]
        usp = context_kv is None and full_ctx_len is not None and full_ctx_len != ctx_len
        if usp:
            self._ensure_usp()
            usp = self._usp_size > 1

        q, gate = self._project_q(draft_hidden, draft_len)

        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)
        k_draft = k_draft.view(bsz, draft_len, self.num_kv_heads, self.head_dim)
        k_draft = self.k_norm(k_draft).transpose(1, 2)
        v_draft = v_draft.view(bsz, draft_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if context_kv is not None:
            # KV Share: the target already normalized and rotated these. Only the
            # draft half needs the rotary table, so it is sized from its positions
            # (context positions belong to the target's RoPE, not this one).
            rope_len = int(draft_position_ids.max().item()) + 1 if draft_position_ids.numel() else 1
            cos, sin = self.rotary_emb(max(rope_len, draft_len), device=q.device)
            q = self.rotary_emb.apply(
                q, cos[draft_position_ids].unsqueeze(1), sin[draft_position_ids].unsqueeze(1)
            )
            k_ctx, v_ctx = context_kv
            want = (bsz, self.num_kv_heads, ctx_len, self.head_dim)
            if tuple(k_ctx.shape) != want or tuple(v_ctx.shape) != want:
                raise ValueError(
                    f"context_kv has shapes {tuple(k_ctx.shape)} / {tuple(v_ctx.shape)}, "
                    f"expected both {want}"
                )
        else:
            full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
            rope_len = int(full_position_ids.max().item()) + 1 if full_position_ids.numel() else 1
            total_len = ctx_len + draft_len
            cos, sin = self.rotary_emb(max(rope_len, total_len), device=q.device)
            q = self.rotary_emb.apply(
                q, cos[draft_position_ids].unsqueeze(1), sin[draft_position_ids].unsqueeze(1)
            )
            k_ctx = self.k_proj(context_hidden)
            v_ctx = self.v_proj(context_hidden)
            k_ctx = k_ctx.view(bsz, ctx_len, self.num_kv_heads, self.head_dim)
            k_ctx = self.k_norm(k_ctx).transpose(1, 2)
            v_ctx = v_ctx.view(bsz, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos_ctx = cos[context_position_ids].unsqueeze(1)
            sin_ctx = sin[context_position_ids].unsqueeze(1)
            k_ctx = self.rotary_emb.apply(k_ctx, cos_ctx, sin_ctx)

        # Draft half is rotated in every path; only the context half is conditional.
        cos_k = cos[draft_position_ids].unsqueeze(1)
        sin_k = sin[draft_position_ids].unsqueeze(1)
        k_draft = self.rotary_emb.apply(k_draft, cos_k, sin_k)

        # The shared K/V come from the frozen target module, which may sit in another
        # dtype than the drafter's activations (the MLA path casts its latent too).
        k_ctx = k_ctx.to(k_draft.dtype)
        v_ctx = v_ctx.to(v_draft.dtype)
        k = torch.cat([k_ctx, k_draft], dim=2)
        v = torch.cat([v_ctx, v_draft], dim=2)

        if usp:
            from angelspec.models.ops.ulysses import all_gather_seq

            k = all_gather_seq(k, self._usp_group)
            v = all_gather_seq(v, self._usp_group)

        if block_mask is not None and q.is_cuda:
            from angelspec.models.ops.flex_attention import (
                compile_friendly_flex_attention,
            )

            attn_output = compile_friendly_flex_attention(
                query=q, key=k, value=v, block_mask=block_mask, enable_gqa=True
            )
        else:
            k = _repeat_kv(k, self.num_kv_groups)
            v = _repeat_kv(v, self.num_kv_groups)
            attn_output = block_mask_sdpa(q, k, v, block_mask, is_causal=False, dropout_p=0.0)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, draft_len, self.num_heads * self.head_dim)
        if gate is not None:
            # Qwen4: the gate rides in the q_proj's trailing half, one scalar per head.
            attn_output = attn_output * torch.sigmoid(gate.reshape(bsz, draft_len, -1))
        return self.o_proj(attn_output)


def build_qwen4_draft_attention(config, layer_idx: int) -> nn.Module:
    """Builder for ``attention_registry``: ``attention_type="qwen4_gqa"``."""
    return Qwen4GQAAttention(config)
