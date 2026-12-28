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

"""Qwen4's target K/V, for a drafter that shares the target's KV (KV Share).

``target_kv_latent.py`` reproduces an **MLA** layer: one ``kv_a_proj_with_mqa``
produces a ``kv_lora_rank``-wide compressed latent plus a ``qk_rope_head_dim`` RoPE
tail, and the drafter expands it with its own ``kv_b_proj``. Qwen4 has no such
tensor. Its full-attention layers are GQA with separate projections:

    k_proj.weight      [num_kv_heads * head_dim, hidden]   (Qwen4: [512, 2048])
    v_proj.weight      [num_kv_heads * head_dim, hidden]
    k_norm.weight      [head_dim]                          (per head, before RoPE)

So "KV Share" against Qwen4 cannot reuse ``TargetKVLatent``. What the drafter can
share is the target's **already-projected** K (normalized, RoPE-applied) and V for
the context tokens — there is nothing smaller to hand over, because GQA keeps full
width per KV head rather than a shared low-rank latent.

This module therefore produces ``k`` ``[B, n_kv, L, D]`` and ``v`` ``[B, n_kv, L, D]``
in head-major layout, the layout the drafter's attention consumes, rather than a
flat latent. A drafter using it must set ``attention_type="qwen4_gqa"`` and must
**not** also project its own context K/V (that is what ``target_kv_layers`` opts out
of for MLA).

Three tensors are loaded, and three parameters exist:

    k_proj.weight
    v_proj.weight
    k_norm.weight

There is no input norm to load. Qwen4's decoder layers have no ``input_layernorm``
(sglang deletes it: "the gated reads normalize the streams themselves"), so the
attention's projections consume the hyper-connection's mixed output directly — which
is exactly the tensor sglang's aux capture now hands the trainer
(``qwen4_exp.py``: capture the attention's compute input). ``kv`` therefore projects
``hidden`` as is; normalizing it first would read a different K/V than the target's.
"""

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from angelspec.models.draft.qwen4_hc import Qwen4GemmaRMSNorm
from angelspec.models.target.target_indexer import (
    _text_config,
    load_layer_tensors,
    load_target_config,
    target_cos_sin,
    target_positions,
    target_rope,
)

#: Module parameter -> checkpoint key below ``<prefix>layers.<L>.``.
#: All three live under ``self_attn``; ``load_layer_tensors`` takes the whole suffix
#: (not the sub-path) because it derives the shared prefix from the anchor's match.
_CHECKPOINT_KEYS = {
    "k_proj.weight": "self_attn.k_proj.weight",
    "v_proj.weight": "self_attn.v_proj.weight",
    "k_norm.weight": "self_attn.k_norm.weight",
}

#: Qwen4 layer types that carry a plain GQA K/V (the full-attention layers).
_GQA_LAYER_TYPES = ("full_attention", "attention")


def check_target_kv_layer(config: dict, layer: int, field: str = "target_kv_layers") -> None:
    """Raise unless target ``layer`` exists, is a full-attention layer, and uses Qwen4 GQA."""
    text = _text_config(config)
    num_layers = int(text["num_hidden_layers"])
    if not 0 <= layer < num_layers:
        raise ValueError(f"{field} entry {layer} is outside the target's {num_layers} layers")
    if not text.get("num_key_value_heads"):
        raise ValueError(
            f"{field} needs a GQA target with num_key_value_heads, which this config lacks: "
            "it is an MLA model, use target_kv_latent instead"
        )
    layer_types = text.get("layer_types")
    if layer_types is not None and str(layer_types[layer]) not in _GQA_LAYER_TYPES:
        raise ValueError(
            f"target layer {layer} is {layer_types[layer]!r}: only full-attention layers "
            f"carry a standalone K/V to share"
        )


class Qwen4TargetKV(nn.Module):
    """Target layer ``layer``'s projected K/V, ready for the drafter's attention.

    ``k`` carries Qwen4's per-head ``k_norm`` and the partial-RoPE rotation; ``v`` is
    the raw projection. Both are ``[B, n_kv_heads, L, D]``.
    """

    def __init__(self, config: dict, layer: int):
        super().__init__()
        check_target_kv_layer(config, layer)
        text = _text_config(config)
        self.layer = int(layer)
        # The captured hidden this layer's K/V is projected from: layer L's attention
        # input, which the trainer captures as target_layer_id L - 1's output. The
        # drafter's ``_index_target_inputs`` takes target layer numbers and subtracts 1.
        self.input_layers = (self.layer,)
        self.num_kv_heads = int(text["num_key_value_heads"])
        self.head_dim = int(text.get("head_dim", text["hidden_size"] // text["num_attention_heads"]))
        self.hidden_size = int(text["hidden_size"])
        self.partial_rotary_factor = float(text.get("partial_rotary_factor", 1.0))
        self.rotary_dim = int(round(self.head_dim * self.partial_rotary_factor))
        eps = float(text.get("rms_norm_eps", 1e-6))

        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        # sglang builds Qwen4's self_attn.k_norm as a GemmaRMSNorm, so the
        # checkpoint weight scales as 1 + w. nn.RMSNorm reads the same tensor and
        # multiplies by w (~0.53 on layer 19), scaling every shared key by ~2.78x.
        self.k_norm = Qwen4GemmaRMSNorm(self.head_dim, eps=eps)
        # Qwen4 rotates only rotary_dim of the head, like its indexer and the drafter.
        self.rotary_emb, self._position_recipe = target_rope(
            config, self.rotary_dim, self.layer
        )
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_pretrained(
        cls, model_path: str, layer: int, device="cuda", dtype: torch.dtype = torch.bfloat16
    ) -> "Qwen4TargetKV":
        module = cls(load_target_config(model_path), layer)
        module.load_weights(model_path)
        module._cast_weights(dtype)
        return module.to(device)

    def _cast_weights(self, dtype: torch.dtype) -> None:
        for m in (self.k_proj, self.v_proj, self.k_norm):
            m.to(dtype)

    def load_weights(self, model_path: str) -> None:
        load_layer_tensors(
            self, model_path, self.layer, _CHECKPOINT_KEYS, "k_proj.weight",
        )

    def mismatch(self, attn: nn.Module) -> Optional[str]:
        """Why ``attn`` cannot consume this K/V as its context, else None.

        Unlike an MLA latent there is nothing here for the drafter to expand: it
        reads these keys with its own RoPE'd queries, so its GQA shape, its partial
        rotary width and its frequencies must all be the target's. ``Qwen4TargetReuse``
        answers through this.
        """
        want = (self.num_kv_heads, self.head_dim)
        got = (getattr(attn, "num_kv_heads", None), getattr(attn, "head_dim", None))
        if got != want:
            return f"(num_kv_heads, head_dim) {want} vs the drafter's {got}"
        draft_rotary = getattr(attn, "rotary_dim", None)
        if draft_rotary is not None and draft_rotary != self.rotary_dim:
            return f"partial rotary width {self.rotary_dim} vs the drafter's {draft_rotary}"
        draft_inv_freq = getattr(getattr(attn, "rotary_emb", None), "inv_freq", None)
        # rtol: the drafter's rotary buffers may have been cast to bf16 with its weights.
        if draft_inv_freq is not None and not torch.allclose(
            self.rotary_emb.inv_freq.float().cpu(),
            draft_inv_freq.float().cpu(),
            rtol=1e-2,
            atol=0.0,
        ):
            return "the RoPE frequencies (rope_theta) differ"
        return None

    @torch.no_grad()
    def kv(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        sp_group=None,
    ):
        """``(k, v)`` each ``[B, n_kv_heads, L, head_dim]``.

        ``hidden`` is the target layer ``layer``'s attention compute input (captured
        at the drafter's ``target_layer_id``, i.e. ``layer - 1`` output). With
        ``sp_group`` it is this rank's contiguous ``[B, L / sp, D]`` shard, whose K/V
        come back for the shard only; the caller gathers them along the sequence.
        """
        bsz, seq_len, _ = hidden.shape
        h = hidden.to(self.k_proj.weight.dtype)
        k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k)

        positions = target_positions(input_ids, self._position_recipe, ctx_doc_ids, position_ids)
        if sp_group is not None:
            world, rank = dist.get_world_size(sp_group), dist.get_rank(sp_group)
            total = input_ids.shape[1]
            if seq_len * world != total:
                raise ValueError(
                    f"hidden is a {seq_len}-position shard, but {total} positions over "
                    f"{world} ranks need {total / world:g}"
                )
            positions = positions[..., rank * seq_len : (rank + 1) * seq_len]
        cos, sin = target_cos_sin(self.rotary_emb, self._position_recipe, positions, seq_len)
        k = self._rope(k, cos, sin)
        return k.transpose(1, 2), v.transpose(1, 2)

    def _rope(self, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Partial RoPE on ``[B, L, n_kv, D]`` over the first ``rotary_dim`` dims.

        The M-RoPE table is ``[B, 3, L, R]`` (one row per text/image/video axis; for
        text all three agree); its per-axis rows are equivalent, so the first is used.
        """
        from angelspec.models.draft.dflash import _rotate_half

        if cos.dim() == 4:
            cos = cos[:, 0]
            sin = sin[:, 0]
        if self.rotary_dim <= 0:
            return k
        cos = cos.to(k.dtype).unsqueeze(-2)  # [B, L, 1, R] over the head axis
        sin = sin.to(k.dtype).unsqueeze(-2)
        if self.rotary_dim == self.head_dim:
            return (k * cos) + (_rotate_half(k) * sin)
        rot, rest = k[..., : self.rotary_dim], k[..., self.rotary_dim :]
        rot = (rot * cos) + (_rotate_half(rot) * sin)
        return torch.cat([rot, rest], dim=-1)
