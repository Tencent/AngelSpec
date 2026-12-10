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

"""Qwen4's QSA indexer, loaded into a drafter.

Qwen4 full-attention layers carry ``self_attn.indexer``, a 4-query / 1-KV-head
128-dim scorer that picks ``index_topk`` context blocks. Three things differ from
DeepSeek-V4.1's indexer that ``TargetIndexer`` reproduces:

1. **One fused projection instead of three.** Qwen4 stores a single
   ``index_qk_proj.weight`` ``[640, 2048]``; DeepSeek stores ``wq_b`` (from a
   ``q_a_proj`` bottleneck), ``wk`` and ``weights_proj`` separately. The 640 rows
   are ``[q (4 x 128 = 512); k (1 x 128 = 128)]`` — the split sglang's
   ``QsaIndexer`` performs (``weight.split((q_width, k_width), dim=0)``, see
   ``sglang/srt/layers/attention/qsa/qsa_indexer.py``).
2. **No score weights.** There is no ``weights_proj``: the per-key score is the
   plain max/sum of query-key dot products over heads. ``weights_proj`` is dropped.
3. **No q_a bottleneck.** ``q_layernorm`` normalizes the 4x128 query directly;
   there is no ``q_a_proj`` / ``q_a_layernorm`` pair.

So this module is deliberately *not* a subclass of ``MTPIndexer``: the weight
shapes and the score formula both differ. It exposes the same
``sparse_indices(...) -> (indices, invalid)`` contract so ``DSV41TargetReuse`` and
the DFly2 context path can call either.

Partial rotary applies here too: only ``head_dim * partial_rotary_factor`` of each
128-dim indexer head rotates (Qwen4: 32 of 128). The rest passes through.

Checkpoint keys (``layers.<L>.self_attn.indexer.*``)::

    index_qk_proj.weight   [640, 2048]
    q_layernorm.weight     [128]
    k_layernorm.weight     [128]

``index_qk_proj`` is split on load into ``q_proj`` ``[512, 2048]`` and
``k_proj`` ``[128, 2048]`` so the two halves get their own norms, matching how
sglang runs them (it normalizes q and k separately after the split).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from angelspec.models.draft.dflash import _rotate_half
from angelspec.models.draft.qwen4_hc import Qwen4GemmaRMSNorm


class Qwen4QSAIndexer(nn.Module):
    """Qwen4 QSA indexer: top-k context block selection for one full-attention layer.

    ``forward``/``sparse_indices`` mirror ``MTPIndexer``'s contract: they return
    ``(indices [B, S, topk], invalid [B, S, 1])`` where ``-1`` marks a short slot.
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = int(getattr(config, "indexer_n_heads", 4))
        self.n_kv_heads = int(getattr(config, "indexer_kv_heads", 1))
        self.head_dim = int(getattr(config, "indexer_head_dim", 128))
        self.index_topk = int(
            getattr(config, "index_topk", None)
            or int(getattr(config, "indexer_budget", 2048))
            // max(1, int(getattr(config, "indexer_compress_ratio", 1)))
        )
        self.hidden_size = int(config.hidden_size)
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        # Fused in the checkpoint as index_qk_proj [q*heads + k*kv_heads, hidden].
        self.q_proj = nn.Linear(self.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            self.hidden_size, self.n_kv_heads * self.head_dim, bias=False
        )
        # sglang builds the indexer's q_layernorm / k_layernorm as GemmaRMSNorm
        # (``qsa_indexer.py``), so the stored weights scale as 1 + w (layer 19:
        # q ~ +0.20, k ~ +0.19); DFlashRMSNorm would multiply by w instead.
        self.q_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)

        self.partial_rotary_factor = float(
            getattr(config, "partial_rotary_factor", 1.0)
        )
        self.rotary_dim = int(round(self.head_dim * self.partial_rotary_factor))
        self.softmax_scale = self.head_dim ** -0.5

    @classmethod
    def from_qk_proj(
        cls, cfg, index_qk_proj: torch.Tensor, q_layernorm: torch.Tensor, k_layernorm: torch.Tensor
    ) -> "Qwen4QSAIndexer":
        """Build from one fused ``index_qk_proj`` and the two 128-dim norms.

        The module is cast to the checkpoint's dtype before the copies so every
        parameter (including the norms, which have no copy of the fused tensor) shares
        one dtype; leaving them fp32 makes the first bf16 activation fail in a linear.
        """
        module = cls(cfg).to(dtype=index_qk_proj.dtype)
        q_rows = module.n_heads * module.head_dim
        k_rows = module.n_kv_heads * module.head_dim
        if index_qk_proj.shape != (q_rows + k_rows, module.hidden_size):
            raise ValueError(
                f"index_qk_proj has shape {tuple(index_qk_proj.shape)}, expected "
                f"({q_rows + k_rows}, {module.hidden_size}); the split assumes "
                f"[q({q_rows}); k({k_rows})] as sglang's QsaIndexer does"
            )
        module.q_proj.weight.data.copy_(index_qk_proj[:q_rows])
        module.k_proj.weight.data.copy_(index_qk_proj[q_rows:])
        module.q_norm.weight.data.copy_(q_layernorm)
        module.k_norm.weight.data.copy_(k_layernorm)
        return module

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate ``x`` ``[B, S, ..., rotary_dim]`` with per-position ``cos/sin [S, rotary_dim]``.

        ``x`` may carry head axes between S and D (``[B, S, H, D]`` for q/k); the
        per-position table is broadcast over them.
        """
        if self.rotary_dim <= 0:
            return x
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        # [S, R] -> [1, S, R] -> [1, S, 1, R]: S rides dim 1, then singleton head axes.
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        while cos.dim() < x.dim():
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        if self.rotary_dim == x.shape[-1]:
            return (x * cos) + (_rotate_half(x) * sin)
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        rot = (rot * cos) + (_rotate_half(rot) * sin)
        return torch.cat([rot, rest], dim=-1)

    @torch.no_grad()
    def project_keys(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Keys ``[B, S, n_kv_heads, head_dim]``, normalized then rotated."""
        bsz, seq_len, _ = hidden_states.shape
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        k = self.k_norm(k)
        return self._rope(k, cos, sin)

    @torch.no_grad()
    def scores(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Per-key scores ``[B, n_heads, S_q, S_k]``; Qwen4 has no ``weights_proj``."""
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(q_resid).view(bsz, seq_len, self.n_heads, self.head_dim)
        q = self.q_norm(q)
        q = self._rope(q, cos, sin)
        k = self.project_keys(hidden_states, cos, sin)
        k = k.permute(0, 2, 1, 3)  # [B, n_kv, S, D]
        if self.n_kv_heads < self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = k[:, :, None].expand(-1, -1, repeat, -1, -1).reshape(
                bsz, self.n_heads, k.shape[2], self.head_dim
            )
        q = q.permute(0, 2, 1, 3)
        return torch.einsum("bhqd,bhkd->bhqk", q, k) * self.softmax_scale

    @torch.no_grad()
    def sparse_indices(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        query_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-k context keys per query, ``-1`` in short slots.

        An attention-mask-free path (dense causal, per ``doc_ids``) so it can be
        compared against ``MTPIndexer`` on short context; the DFly2 production path
        takes target indices, not these.
        """
        bsz, seq_len, _ = hidden_states.shape
        logits = self.scores(hidden_states, q_resid, cos, sin)  # [B,H,Sq,Sk]
        score = logits.amax(dim=1)  # Qwen4: no learned per-head weights
        total_len = score.shape[-1]

        # Causal window per query: query i attends to keys <= query_offset + i.
        q_pos = torch.arange(seq_len, device=score.device) + query_offset
        k_pos = torch.arange(total_len, device=score.device)
        causal = k_pos[None, :] <= q_pos[:, None]  # [Sq, Sk]
        # One leading singleton axis broadcasts over batch; two would upcast score to
        # 4-D and break the later topk/pad on a 3-D tensor.
        score = score.masked_fill(~causal[None], float("-inf"))

        k = min(self.index_topk, total_len)
        idx = score.topk(k, dim=-1).indices  # [B, Sq, k]
        if k < self.index_topk:
            pad = torch.full(
                (bsz, seq_len, self.index_topk - k),
                -1,
                dtype=idx.dtype,
                device=idx.device,
            )
            idx = torch.cat([idx, pad], dim=-1)
        invalid = (idx < 0).any(-1, keepdim=True)
        return idx, invalid


def build_qwen4_indexer(config) -> Qwen4QSAIndexer:
    return Qwen4QSAIndexer(config)
