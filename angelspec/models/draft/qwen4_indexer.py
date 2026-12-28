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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Qwen4's QSA indexer, as the target runs it.

Qwen4 full-attention layers carry ``self_attn.indexer``: a 4-query / 1-KV-head,
128-dim scorer that picks which context tokens the layer's sparse attention reads.
``angelspec/models/target/qwen4_target.py`` loads one per ``target_index_layer`` and
asks it for each draft block's context candidates, so what this module computes has
to be the target's own selection, not a look-alike. Three things differ from
DeepSeek-V4.1's indexer (``MTPIndexer`` / ``TargetIndexer``):

1. **One fused projection instead of three.** Qwen4 stores a single
   ``index_qk_proj.weight`` ``[640, 2048]``; DeepSeek stores ``wq_b`` (from a
   ``q_a_proj`` bottleneck), ``wk`` and ``weights_proj`` separately. The 640 rows
   are ``[q (4 x 128 = 512); k (1 x 128 = 128)]`` — the split sglang's
   ``QSAIndexer`` performs (``weight.split((q_width, k_width), dim=0)``, see
   ``sglang/srt/layers/attention/qsa/qsa_indexer.py``).
2. **No score weights.** There is no ``weights_proj``. The score of a key is
   ``relu(q_h . k).sum_h / sqrt(head_dim)`` in fp32, every head weighted equally.
3. **No q_a bottleneck.** ``q_layernorm`` normalizes the 4x128 query directly.

And two things differ from a plain per-token top-k, both of which change which
tokens come out:

4. **Keys are compressed 4 tokens to a block.** ``indexer_compress_ratio=4``: the
   raw projected keys of each aligned group of 4 tokens are averaged in fp32, and
   only then does ``k_layernorm`` and RoPE run — at the group's *first* token's
   position. Selection is over blocks; a selected block contributes all 4 of its
   tokens.
5. **Block-granular visibility.** A query at position ``p`` sees the
   ``(p + 1) // 4`` complete blocks before it, not the tokens ``<= p``.

RoPE here is the attention's, not a fraction of the index head: sglang hands
``QSAIndexer`` the layer's own ``rotary_emb`` and rotates ``rotary_dim`` of it
(Qwen4: 64 of the attention's 256-wide head, at ``rope_theta=1e7``). Taking
``indexer_head_dim * partial_rotary_factor`` instead gives 32 dims at whatever
theta the caller defaults to, which is a different rotation with no shape error to
show for it.

The target's RoPE is M-RoPE with ``mrope_section=[11, 11, 10]`` and
``mrope_interleaved=True``. For text all three position axes are equal, so the
interleaving selects the same angle whichever axis a pair reads and a 1-D table is
exact; the drafter only ever drafts text.

Checkpoint keys (``layers.<L>.self_attn.indexer.*``)::

    index_qk_proj.weight   [640, 2048]
    q_layernorm.weight     [128]
    k_layernorm.weight     [128]
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from angelspec.models.draft.dflash import _rotate_half
from angelspec.models.draft.qwen4_hc import Qwen4GemmaRMSNorm
from angelspec.models.target.target_indexer import document_starts

#: fp32 score workspace ``[anchor_rows, compressed_blocks, heads]`` per chunk.
_SCORE_BUDGET_BYTES = 64 * 1024 * 1024


class Qwen4QSAIndexer(nn.Module):
    """Qwen4's QSA indexer: compressed-key block scoring and top-k expansion."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = int(getattr(config, "indexer_n_heads", 4))
        self.n_kv_heads = int(getattr(config, "indexer_kv_heads", 1))
        self.head_dim = int(getattr(config, "indexer_head_dim", 128))
        self.hidden_size = int(config.hidden_size)
        self.compress_ratio = int(getattr(config, "indexer_compress_ratio", 1))
        self.indexer_budget = int(getattr(config, "indexer_budget", 2048))
        if self.compress_ratio < 1:
            raise ValueError(f"indexer_compress_ratio must be >= 1, got {self.compress_ratio}")
        if self.n_kv_heads != 1:
            raise ValueError(f"Qwen4's QSA indexer has one KV head, got {self.n_kv_heads}")
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        # Fused in the checkpoint as index_qk_proj [q*heads + k*kv_heads, hidden].
        self.q_proj = nn.Linear(self.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            self.hidden_size, self.n_kv_heads * self.head_dim, bias=False
        )
        # sglang builds the indexer's q_layernorm / k_layernorm as GemmaRMSNorm
        # (``qsa_indexer.py``), so the stored weights scale as 1 + w (layer 19:
        # q ~ +0.20, k ~ +0.19); a plain weight*x norm would multiply by w instead.
        self.q_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)

        # The rotated width is the attention's rotary_dim (see the module docstring).
        # ``rotary_dim`` wins when the caller knows it; otherwise fall back to the
        # index head's own partial factor, which is what a standalone drafter-side
        # indexer with no attention to borrow from can use.
        self.partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_dim = int(
            getattr(config, "rotary_dim", None)
            or round(self.head_dim * self.partial_rotary_factor)
        )
        if not 0 < self.rotary_dim <= self.head_dim or self.rotary_dim % 2:
            raise ValueError(
                f"the indexer rotates {self.rotary_dim} of {self.head_dim} dims: it must be "
                "positive, even and fit the index head (sglang requires the attention's "
                "rotary_dim to fit it)"
            )
        self.rope_theta = float(
            getattr(config, "rope_theta", None)
            or (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
        )
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # ``logits = relu(scores).sum(-1) / (score_scale or sqrt(head_dim))``.
        self.score_scale = math.sqrt(self.head_dim)

    def _apply(self, fn, recurse=True):
        # A model-wide .to(bf16) must not round the frequencies (see Qwen4PartialRotaryEmbedding).
        inv_freq = self.inv_freq
        super()._apply(fn, recurse)
        if not inv_freq.is_meta:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def cos_sin(self, positions: torch.Tensor):
        """fp32 ``(cos, sin)`` ``[..., rotary_dim]`` at ``positions`` (any integer shape)."""
        freqs = positions.to(device=self.inv_freq.device).float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """NeoX-style rotation of ``x``'s leading ``rotary_dim`` dims.

        ``x`` is ``[B, S, H, D]`` and ``cos`` / ``sin`` are ``[B, S, rotary_dim]``, so the
        table broadcasts over the head axis.
        """
        cos = cos.to(x.dtype).unsqueeze(-2)
        sin = sin.to(x.dtype).unsqueeze(-2)
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        rot = (rot * cos) + (_rotate_half(rot) * sin)
        return torch.cat([rot, rest], dim=-1)

    def project_queries(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[B, S, n_heads, head_dim]`` normalized, not yet rotated."""
        q = self.q_proj(hidden).view(*hidden.shape[:-1], self.n_heads, self.head_dim)
        return self.q_norm(q)

    def project_token_keys(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[B, S, n_kv_heads, head_dim]`` raw projections; ``k_layernorm`` runs after pooling."""
        k = self.k_proj(hidden).view(*hidden.shape[:-1], self.n_kv_heads, self.head_dim)
        return k

    def compress_keys(
        self, token_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """``[B, S, n_kv, D]`` raw keys -> ``[B, S // ratio, n_kv, D]`` compressed keys.

        sglang's order (``update_key_state_and_compress``): fp32 mean over each
        aligned group of ``compress_ratio`` tokens, cast back, then ``k_layernorm``,
        then RoPE at the group's first token's position. Normalizing before pooling
        would average four differently-scaled vectors, which is a different key.
        """
        bsz, seq_len = token_k.shape[:2]
        ratio = self.compress_ratio
        blocks = seq_len // ratio
        if blocks == 0:
            return token_k.new_empty((bsz, 0, self.n_kv_heads, self.head_dim))
        grouped = token_k[:, : blocks * ratio].reshape(
            bsz, blocks, ratio, self.n_kv_heads, self.head_dim
        )
        pooled = grouped.float().mean(dim=2).to(token_k.dtype)
        pooled = self.k_norm(pooled)
        return self._rope(pooled, cos[:, : blocks * ratio : ratio], sin[:, : blocks * ratio : ratio])

    @torch.no_grad()
    def candidate_indices(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        anchor_positions: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        topk: Optional[int] = None,
    ) -> torch.Tensor:
        """``[B, n_anchors, topk]`` long: the context tokens each anchor's indexer pick reads.

        For anchor ``a`` the query is the token at ``a - 1`` (the last accepted one)
        and the candidates are the ``topk`` highest-scoring tokens among those the
        target would let it read: the complete compressed blocks inside
        ``[doc_start(a), a)``. ``-1`` fills the slots of an anchor with fewer tokens
        than that. Each selected block contributes all of its tokens, so a row lists
        no position twice.

        Args:
            hidden: ``[B, L, hidden_size]`` the target layer's attention input — the
                tensor its own ``index_qk_proj`` consumes.
            positions: ``[B, L]`` the target's (doc-local) positions for RoPE.
            anchor_positions: ``[B, n_anchors]``.
            ctx_doc_ids: ``[B, L]`` packed-document ids (padding ``-1``), or ``None``.
            topk: candidate tokens per anchor; the target's ``indexer_budget`` by default.
        """
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        topk = int(topk or self.indexer_budget)
        ratio = self.compress_ratio
        blocks = seq_len // ratio
        block_topk = min(-(-topk // ratio), blocks)
        anchors = anchor_positions.to(device=device, dtype=torch.long)
        if bool((anchors >= seq_len).any()):
            raise ValueError(
                f"anchor_positions must index into the {seq_len}-token sequence, got max "
                f"{int(anchors.max())}"
            )
        out = torch.full(
            (bsz, anchors.shape[1], topk), -1, dtype=torch.long, device=device
        )
        if blocks == 0 or block_topk == 0:
            return out

        cos, sin = self.cos_sin(positions)
        doc_start = document_starts(ctx_doc_ids, bsz, seq_len, device)
        block_first = torch.arange(blocks, device=device) * ratio
        block_last = block_first + ratio - 1
        offsets = torch.arange(ratio, device=device)
        row_chunk = max(
            1, _SCORE_BUDGET_BYTES // (blocks * self.n_heads * torch.float32.itemsize)
        )

        for b in range(bsz):
            keys = self.compress_keys(
                self.project_token_keys(hidden[b : b + 1]), cos[b : b + 1], sin[b : b + 1]
            )[0, :, 0]
            rows = (anchors[b] - 1).clamp(min=0)
            allowed = (block_first[None, :] >= doc_start[b].gather(0, anchors[b])[:, None]) & (
                block_last[None, :] < anchors[b][:, None]
            )
            for lo in range(0, rows.shape[0], row_chunk):
                sl = slice(lo, lo + row_chunk)
                q = self.project_queries(hidden[b, rows[sl]].unsqueeze(0))
                q = self._rope(q, cos[b, rows[sl]].unsqueeze(0), sin[b, rows[sl]].unsqueeze(0))
                # fp32 throughout, as qsa_mqa_prefill's torch reference does.
                scores = torch.einsum("nh d,m d->nmh", q[0].float(), keys.float())
                logits = scores.relu().sum(dim=-1) / self.score_scale
                logits = logits.masked_fill(~allowed[sl], float("-inf"))
                picked = logits.topk(block_topk, dim=-1)
                selected = torch.where(
                    picked.values > float("-inf"), picked.indices, -1
                )
                tokens = torch.where(
                    selected.unsqueeze(-1) >= 0,
                    selected.unsqueeze(-1) * ratio + offsets,
                    -1,
                ).flatten(1)[:, :topk]
                out[b, sl, : tokens.shape[1]] = tokens
        return out


def build_qwen4_indexer(config) -> Qwen4QSAIndexer:
    return Qwen4QSAIndexer(config)
