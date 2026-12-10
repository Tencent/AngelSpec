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

"""Qwen4's target-side reuse: the frozen tensors a drafter reads from the target.

Plays the role ``DSV41TargetReuse`` plays for DeepSeek-V4.1 — it is the object
``dflash_trainer._target_reuse`` returns, and the drafter calls its ``indexers()`` and
``kv_modules()`` to attach frozen context sources. The difference is structural:
DeepSeek hands over a compressed MLA latent, Qwen4 hands over already-projected GQA
K/V, so ``kv_modules`` returns :class:`angelspec.models.target.qwen4_kv.Qwen4TargetKV`
and ``indexers`` returns :class:`Qwen4TargetIndexer` (a thin wrapper over
:class:`angelspec.models.draft.qwen4_indexer.Qwen4QSAIndexer`).

Neither module holds a "reuse" wrapper with per-layer parts, unlike DS-V4.1: Qwen4
has no KV-source remapping or candidate block machinery — every sharing layer reads
its own K/V and its own indexer directly.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from angelspec.models.draft.qwen4_indexer import Qwen4QSAIndexer
from angelspec.models.target.qwen4_kv import Qwen4TargetKV, check_target_kv_layer
from angelspec.models.target.target_indexer import (
    _text_config,
    document_starts,
    load_target_config,
)

#: Layer types that carry a QSA indexer (Qwen4's full-attention layers).
_QSA_LAYER_TYPES = ("full_attention", "attention")


def check_qwen4_index_layer(config: dict, layer: int) -> None:
    """Raise unless target ``layer`` exists and is a Qwen4 full-attention layer.

    Qwen4 spells its indexer presence with ``layer_types == "full_attention"`` and
    ``indexer_*`` fields, not DeepSeek's ``index_topk`` / DSA layer names, so
    ``target_indexer.check_target_index_layer`` rejects it by design. This is the Qwen4
    counterpart; it asserts the same thing in Qwen4's vocabulary.
    """
    text = _text_config(config)
    num_layers = int(text["num_hidden_layers"])
    if not 0 <= layer < num_layers:
        raise ValueError(f"target_index_layer={layer} is outside the target's {num_layers} layers")
    for key in ("indexer_n_heads", "indexer_head_dim"):
        if text.get(key) is None:
            raise ValueError(
                f"target_index_layer needs a Qwen4 target with {key}; this config lacks it"
            )
    layer_types = text.get("layer_types")
    if layer_types is not None and str(layer_types[layer]) not in _QSA_LAYER_TYPES:
        raise ValueError(
            f"target layer {layer} is {layer_types[layer]!r}, not a full-attention layer: "
            "it has no QSA indexer"
        )

#: ``model_type`` values Qwen4 configs carry (``qwen4_moe`` aliases to ``qwen4_exp``).
QWEN4_MODEL_TYPES = ("qwen4_moe", "qwen4_exp", "qwen4")


def is_qwen4_target(config: dict) -> bool:
    return any(
        str(c.get("model_type")) in QWEN4_MODEL_TYPES for c in (config, _text_config(config))
    )


class Qwen4TargetIndexer:
    """``target_index_layer``'s candidate pick per draft block, in ``TargetIndexer``'s place.

    Wraps a :class:`Qwen4QSAIndexer` so the drafter can call ``candidate_indices`` the
    same way it does for the MLA families.
    """

    def __init__(self, indexer: Qwen4QSAIndexer, layer: int, topk: int):
        self.indexer = indexer
        self.layer = int(layer)
        self.topk = int(topk)
        self.input_layers = (max(0, self.layer - 1),)

    def candidate_indices(
        self,
        hidden: Sequence[torch.Tensor],
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``[B, n_blocks, topk]`` long. ``hidden`` is the one captured input layer.

        ``topk`` counts *tokens*: the target's indexer selects whole 4-token blocks, and
        a block's four tokens all become candidates.
        """
        (h,) = hidden
        bsz, seq_len, _ = h.shape
        # Text-only drafting: the target's M-RoPE axes agree on every position, so the
        # positions are the doc-local token index (see Qwen4QSAIndexer's docstring).
        positions = torch.arange(seq_len, device=h.device).expand(bsz, -1) - document_starts(
            ctx_doc_ids, bsz, seq_len, h.device
        )
        return self.indexer.candidate_indices(
            h, positions, anchor_positions, ctx_doc_ids=ctx_doc_ids, topk=self.topk
        )


class Qwen4TargetReuse(nn.Module):
    """Frozen Qwen4 target tensors behind :class:`Qwen4TargetKV` and ``Qwen4QSAIndexer``."""

    def __init__(
        self,
        config: dict,
        kv_layers: Sequence[int],
        index_layers: Sequence[int],
        topk: Optional[int] = None,
    ):
        super().__init__()
        if not is_qwen4_target(config):
            raise ValueError("Qwen4TargetReuse needs a Qwen4 target config")
        text = _text_config(config)
        self.kv_layers = sorted({int(layer) for layer in kv_layers})
        self.index_layers = sorted({int(layer) for layer in index_layers})
        for layer in self.kv_layers:
            check_target_kv_layer(config, layer, "target_kv_layers")
        for layer in self.index_layers:
            check_qwen4_index_layer(config, layer)
        if self.index_layers and (isinstance(topk, bool) or not isinstance(topk, int) or topk < 1):
            raise ValueError(f"topk must be a positive int, got {topk!r}")
        self.topk = topk

        self.kv_modules_by_layer = nn.ModuleDict()
        for layer in self.kv_layers:
            self.kv_modules_by_layer[str(layer)] = Qwen4TargetKV(config, layer)
        self.indexers_by_layer = nn.ModuleDict()
        for layer in self.index_layers:
            self.indexers_by_layer[str(layer)] = _Qwen4IndexerHolder(config, layer)
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_config(
        cls, model_path: str, kv_layers, index_layers, topk=None, device="cuda"
    ) -> "Qwen4TargetReuse":
        module = cls(load_target_config(model_path), kv_layers, index_layers, topk)
        return module.to(device=device, dtype=torch.bfloat16)

    @classmethod
    def from_pretrained(
        cls, model_path: str, kv_layers, index_layers, topk=None, device="cuda"
    ) -> "Qwen4TargetReuse":
        module = cls(load_target_config(model_path), kv_layers, index_layers, topk)
        module.load_weights(model_path)
        return module.to(device=device, dtype=torch.bfloat16)

    def load_weights(self, model_path: str) -> None:
        for layer in self.kv_layers:
            self.kv_modules_by_layer[str(layer)].load_weights(model_path)
        for layer in self.index_layers:
            self.indexers_by_layer[str(layer)].load_weights(model_path)

    def kv_modules(self) -> List[Qwen4TargetKV]:
        return [self.kv_modules_by_layer[str(layer)] for layer in self.kv_layers]

    def indexers(self) -> List[Qwen4TargetIndexer]:
        return [
            Qwen4TargetIndexer(self.indexers_by_layer[str(l)].module, l, self.topk)
            for l in self.index_layers
        ]

    def kv_inputs(self, layer: int) -> Tuple[int, ...]:
        # Qwen4 K/V at layer L is projected from layer L's own input, i.e. L-1's output.
        return (max(0, int(layer) - 1),)

    def index_inputs(self, layer: int) -> Tuple[int, ...]:
        return (max(0, int(layer) - 1),)

    def draft_mismatch(self, attn: nn.Module) -> Optional[str]:
        """Why ``attn`` cannot consume these K/V as its context, else None.

        The drafter's attention must run Qwen4's GQA shape: same KV head count, head
        width and partial-rotary width. A plain GQA or an MLA drafter does not.
        """
        want = (self.kv_modules()[0].num_kv_heads, self.kv_modules()[0].head_dim)
        got = (getattr(attn, "num_kv_heads", None), getattr(attn, "head_dim", None))
        if got != want:
            return f"(num_kv_heads, head_dim) {want} vs the drafter's {got}"
        rope = (self.kv_modules()[0].rotary_dim, getattr(attn, "rotary_dim", None))
        if rope[1] is not None and rope[0] != rope[1]:
            return f"partial rotary width {rope[0]} vs the drafter's {rope[1]}"
        return None


class _Qwen4IndexerHolder(nn.Module):
    """ModuleDict-friendly holder so the indexer's weights move with ``.to(...)``."""

    def __init__(self, config: dict, layer: int):
        super().__init__()
        self.module = Qwen4QSAIndexer(_indexer_cfg(config))
        self.layer = int(layer)

    def load_weights(self, model_path: str) -> None:
        from safetensors import safe_open

        from angelspec.models.target.target_indexer import load_layer_tensors

        layer = self.layer
        keys = {
            "q_proj.weight": "self_attn.indexer.index_qk_proj.weight",
            "k_norm.weight": "self_attn.indexer.k_layernorm.weight",
            "q_norm.weight": "self_attn.indexer.q_layernorm.weight",
        }
        # The fused qk projection needs a split, which ``load_layer_tensors`` cannot do
        # (it copies one key into one tensor). Read it here and split by Qwen4's
        # [q(4x128); k(1x128)] convention, the same order sglang's QsaIndexer uses.
        import glob
        import json
        import os

        index_files = glob.glob(os.path.join(model_path, "*.index.json"))
        with open(index_files[0]) as f:
            weight_map = json.load(f)["weight_map"]
        anchor = f"layers.{layer}.self_attn.indexer.index_qk_proj.weight"
        matches = [k for k in weight_map if k == anchor or k.endswith("." + anchor)]
        if len(matches) != 1:
            raise KeyError(f"expected one '*{anchor}', found {matches}")
        prefix = matches[0][: -len("self_attn.indexer.index_qk_proj.weight")]

        def read(suffix: str) -> torch.Tensor:
            key = prefix + suffix
            with safe_open(os.path.join(model_path, weight_map[key]), "pt") as f:
                return f.get_tensor(key)

        qk = read("self_attn.indexer.index_qk_proj.weight")
        qn = read("self_attn.indexer.q_layernorm.weight")
        kn = read("self_attn.indexer.k_layernorm.weight")
        q_rows = self.module.n_heads * self.module.head_dim
        with torch.no_grad():
            self.module.q_proj.weight.copy_(qk[:q_rows])
            self.module.k_proj.weight.copy_(qk[q_rows:])
            self.module.q_norm.weight.copy_(qn)
            self.module.k_norm.weight.copy_(kn)


def _indexer_cfg(config: dict):
    """A Qwen4QSAIndexer-compatible view of the target config's indexer fields."""
    text = _text_config(config)

    class _Cfg:
        pass

    c = _Cfg()
    c.hidden_size = int(text["hidden_size"])
    c.indexer_n_heads = int(text["indexer_n_heads"])
    c.indexer_kv_heads = int(text.get("indexer_kv_heads", 1))
    c.indexer_head_dim = int(text["indexer_head_dim"])
    c.indexer_budget = int(text.get("indexer_budget", 2048))
    c.indexer_compress_ratio = int(text.get("indexer_compress_ratio", 1))
    c.partial_rotary_factor = float(text.get("partial_rotary_factor", 1.0))
    c.rms_norm_eps = float(text.get("rms_norm_eps", 1e-6))
    # sglang hands QSAIndexer the layer's own attention RoPE and rotates ``rotary_dim``
    # of it (``_validate_config`` only requires that width to fit the index head), so
    # the indexer's rotary width and theta are the attention's, not the index head's.
    attn_head_dim = int(text.get("head_dim", text["hidden_size"] // text["num_attention_heads"]))
    c.rotary_dim = int(round(attn_head_dim * c.partial_rotary_factor))
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    c.rope_theta = float(rope.get("rope_theta", text.get("rope_theta", 10000.0)))
    return c
