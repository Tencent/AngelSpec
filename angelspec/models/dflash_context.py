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

"""DFlash context routing: target indexers, shared latents and attention probes."""

from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from angelspec.models.draft.dflash import DFlashDraftModel
from angelspec.models.draft.dflash_config import (
    KERNEL_FREE_DSA_BACKENDS,
    target_layers_per_draft_layer,
    windows_per_draft_layer,
)
from angelspec.models.ops.attention.dsa_kernels import is_dsa_kernel
from angelspec.models.ops.attention.tilelang_dsa import DSA_INDEX_ALIGNMENT
from angelspec.models.ops.ulysses import all_gather_seq
from angelspec.utils.logging import logger


def _candidate_overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``[B, n_blocks]``: the share of each block's ``a`` candidates that ``b`` also picks.

    Both are ``[B, n_blocks, K]`` candidate indices, ``-1`` in unused slots.
    """
    b_sorted = b.sort(-1).values
    pos = torch.searchsorted(b_sorted, a.contiguous()).clamp(max=b_sorted.shape[-1] - 1)
    hit = (b_sorted.gather(-1, pos) == a) & (a >= 0)
    return hit.sum(-1) / (a >= 0).sum(-1).clamp(min=1)


#: Candidate-set metrics, in the order their sums and counts are all_reduced. Every key
#: is emitted whenever any of them is on (a config fact, so the collective stays
#: symmetric); the trainer drops the ones no rank counted.
INDEX_METRIC_KEYS = ("index_union_size",)


def _sum_and_count(values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(sum, count)`` of ``values``, which the trainer divides after its all_reduce.

    Reducing a per-rank mean instead would weigh a rank holding one block the same as one
    holding a thousand, and a rank holding none would fold in a 0: on an eval set with
    fewer samples than ranks (codespan_64k has 32 for 64) that halved the reported value.
    Carrying both parts also keeps the collective symmetric, which is what a metric a rank
    could otherwise drop needs.
    """
    flat = values.detach().float()
    return flat.sum(), torch.full((), float(flat.numel()), device=flat.device)


def _union_candidate_rows(indices: torch.Tensor) -> torch.Tensor:
    """Set-union along the last dim of ``[B, N, *]`` candidate indices (``-1`` unused).

    Returns a sorted, ``-1``-padded tensor of the same rank; used by
    ``target_index_union_layers`` (several target indexers at the same anchors).
    """
    if indices.ndim != 3:
        raise ValueError(f"expected [B, N, K], got {tuple(indices.shape)}")
    pad = torch.iinfo(indices.dtype).max
    ids = indices.masked_fill(indices < 0, pad).sort(dim=-1).values
    repeat = F.pad(ids[..., 1:] == ids[..., :-1], (1, 0), value=False)
    ids = ids.masked_fill(repeat, pad).sort(dim=-1).values
    return ids.masked_fill(ids == pad, -1)


def _union_layer_candidates(indices_by_layer: List[torch.Tensor]) -> torch.Tensor:
    """``[B, N, n_layers * K]``: set-union of several ``[B, N, K]`` indexer picks."""
    if not indices_by_layer:
        raise ValueError("need at least one layer's candidates to union")
    shape0 = indices_by_layer[0].shape
    for i, indices in enumerate(indices_by_layer):
        if indices.ndim != 3 or indices.shape[:2] != shape0[:2]:
            raise ValueError(
                f"layer candidates[{i}] shape {tuple(indices.shape)} != {tuple(shape0[:2])} + K"
            )
    return _union_candidate_rows(torch.cat(indices_by_layer, dim=-1))


def _target_latent_mismatch(module: nn.Module, attn: nn.Module, draft_config) -> Optional[str]:
    """Why ``module``'s latents cannot replace ``attn``'s own context latents, else None.

    The drafter reads them with its own RoPE'd queries and ``kv_b_proj``, so the latent
    widths, the RoPE frequencies and the M-RoPE layout must all agree. A module with a
    ``mismatch`` method (DeepSeek-V4.1's) answers for itself.
    """
    if hasattr(module, "mismatch"):
        return module.mismatch(attn)
    widths = (module.kv_lora_rank, module.qk_rope_head_dim)
    expected = (attn.kv_lora_rank, attn.qk_rope_head_dim)
    if widths != expected:
        return f"(kv_lora_rank, qk_rope_head_dim) {widths} vs the drafter's {expected}"
    if not attn.qk_rope_head_dim:
        # NoPE (glm53_mla): no positions in the latent to agree on.
        return None
    # rtol: the drafter's rotary buffers may have been cast to bf16 with its weights.
    if not torch.allclose(
        module.rotary_emb.inv_freq.float().cpu(),
        attn.rotary_emb.inv_freq.float().cpu(),
        rtol=1e-2,
        atol=0.0,
    ):
        return "the RoPE frequencies (rope_theta) differ"
    recipe = module._position_recipe
    if (recipe is not None) != bool(attn.uses_mrope):
        return "the M-RoPE layout (mrope_section / mrope_interleaved) differs"
    if recipe is None:
        return None
    layout = (tuple(module.rotary_emb.section), bool(module.rotary_emb.interleaved))
    draft_layout = (tuple(attn.rotary_emb.section), bool(attn.rotary_emb.interleaved))
    if layout != draft_layout:
        return (
            f"the M-RoPE layout (mrope_section, mrope_interleaved) {layout} vs the "
            f"drafter's {draft_layout}"
        )
    names = ("image_start_token_id", "image_end_token_id", "image_newline_token_id")
    token_ids = tuple(getattr(recipe, name) for name in names)
    draft_token_ids = tuple(getattr(draft_config, name, None) for name in names)
    if getattr(draft_config, "position_provider", None) != "provided" and (
        token_ids != draft_token_ids
    ):
        return f"image token ids {token_ids} vs the drafter's {draft_token_ids}"
    return None


class DFlashContextMixin:
    """Resolve each layer's context without registering the frozen target modules."""

    def _init_target_context(self, draft_model, cfg) -> None:
        # Target-indexer context candidates (DFlashConfig.target_index_layer) and target
        # KV reuse (DFlashConfig.target_kv_layers), each resolved to one target layer per
        # draft layer. The trainer attaches one frozen TargetIndexer / TargetKVLatent per
        # distinct target layer, held in plain lists rather than registered, so they are
        # neither FSDP-wrapped nor saved with the drafter.
        num_layers = len(getattr(draft_model, "layers", []))
        # A drafter without .layers still needs its one mask under the shared window.
        self._context_windows = windows_per_draft_layer(self.context_local_window, num_layers) or [
            self.context_local_window
        ]
        self.target_index_layer = getattr(cfg, "target_index_layer", None)
        self.target_index_topk = getattr(cfg, "target_index_topk", None)
        self._target_index_layers = target_layers_per_draft_layer(
            self.target_index_layer, num_layers
        )
        self.target_kv_layers = target_layers_per_draft_layer(
            getattr(cfg, "target_kv_layers", None), num_layers
        )
        # Shared union of several target indexers' top-k. Mean cardinality over kept blocks
        # is logged as index_union_size.
        union_layers = getattr(cfg, "target_index_union_layers", None)
        self._index_union_layers = (
            [int(layer) for layer in union_layers] if union_layers is not None else None
        )
        self._index_union_size: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        # Target layer L reads its input from captured target_layer_id L - 1. Modules that
        # read further layers (DeepSeek-V4.1's KV source) add theirs when attached.
        self._target_hidden_index = {
            layer: list(draft_model.target_layer_ids).index(layer - 1)
            for layer in (
                (self._target_index_layers or [])
                + (self.target_kv_layers or [])
                + (self._index_union_layers or [])
            )
            if layer is not None
        }
        # DeepSeek-V4.1's context is window + global latents, which only key lists can address.
        self._two_segment_kv = (
            self.target_kv_layers is not None
            and getattr(cfg, "attention_type", None) == "dsv41_mla"
        )
        if (
            self.target_kv_layers is not None
            or len(set(self._target_index_layers or [])) > 1
            or len(set(self._context_windows)) > 1
            or getattr(cfg, "context_kv_source_layers", None) is not None
        ) and type(draft_model).forward is not DFlashDraftModel.forward:
            raise ValueError(
                "per-layer target layers (target_kv_layers, or a target_index_layer list naming "
                "several layers), per-layer context_local_window lists and "
                "context_kv_source_layers are routed by DFlashDraftModel.forward, which "
                f"{type(draft_model).__name__} overrides"
            )
        self._target_indexer_ref: list = []
        self._target_kv_latent_ref: list = []
        self._target_index_logged = False
        self._target_kv_logged = False
        # Key-list backends (DSA kernels or KERNEL_FREE_DSA_BACKENDS) take the candidates as index
        # lists with no block mask; flex would look each up per element and score every tile.
        attns = [getattr(layer, "self_attn", None) for layer in getattr(draft_model, "layers", [])]
        backends = [getattr(attn, "dsa_backend", None) for attn in attns]
        listed = [
            is_dsa_kernel(backend) or backend in KERNEL_FREE_DSA_BACKENDS for backend in backends
        ]
        self._sparse_kv_alignment = max(
            [
                attn.dsa_kernel.index_alignment
                for attn in attns
                if getattr(attn, "dsa_kernel", None)
            ]
            or [DSA_INDEX_ALIGNMENT]
        )
        if self.target_index_layer is not None and any(listed) and not all(listed):
            raise ValueError(
                f"target_index_layer needs every attention layer on one backend, got {backends}"
            )
        self._sparse_kv_attention = (
            (self.target_index_layer is not None and bool(listed) and all(listed))
            or bool(getattr(draft_model, "sparse_kv_attention", False))
            or self._two_segment_kv
        )

    def attach_target_indexer(self, indexer: nn.Module) -> None:
        """Hand over the frozen ``TargetIndexer`` that picks each block's context candidates."""
        self.attach_target_indexers([indexer])

    def attach_target_indexers(self, indexers: List[nn.Module]) -> None:
        """Hand over one frozen ``TargetIndexer`` per scored target index layer."""
        if self.target_index_layer is None:
            raise ValueError("the drafter config sets no target_index_layer")
        want = sorted(
            set(self._index_union_layers)
            if self._index_union_layers is not None
            else {layer for layer in self._target_index_layers if layer is not None}
        )
        if sorted(indexer.layer for indexer in indexers) != want or any(
            indexer.topk != self.target_index_topk for indexer in indexers
        ):
            got = ", ".join(
                f"TargetIndexer(layer={indexer.layer}, topk={indexer.topk})"
                for indexer in indexers
            )
            raise ValueError(
                f"{got} does not match the drafter config (target_index_layer="
                f"{self.target_index_layer}, target_index_union_layers="
                f"{self._index_union_layers}, target_index_topk={self.target_index_topk})"
            )
        self._index_target_inputs(indexers)
        self._target_indexer_ref = list(indexers)

    def _index_target_inputs(self, modules: List) -> None:
        captured = list(self.draft_model.target_layer_ids)
        for module in modules:
            for layer in getattr(module, "input_layers", ()):
                if layer - 1 not in captured:
                    raise ValueError(
                        f"{type(module).__name__}(layer={module.layer}) reads target layer "
                        f"{layer}'s input, but target_layer_id {layer - 1} is not captured "
                        f"(target_layer_ids={captured})"
                    )
                self._target_hidden_index[layer] = captured.index(layer - 1)

    def _target_inputs(self, module, hidden_states_list: List[torch.Tensor]):
        layers = getattr(module, "input_layers", None)
        if layers is None:
            return hidden_states_list[self._target_hidden_index[module.layer]]
        return [hidden_states_list[self._target_hidden_index[layer]] for layer in layers]

    def attach_target_kv_latents(self, modules: List[nn.Module]) -> None:
        """Hand over one frozen ``TargetKVLatent`` per target layer in ``target_kv_layers``."""
        if self.target_kv_layers is None:
            raise ValueError("the drafter config sets no target_kv_layers")
        if sorted(module.layer for module in modules) != sorted(set(self.target_kv_layers)):
            raise ValueError(
                f"TargetKVLatent layers {[module.layer for module in modules]} do not match "
                f"the drafter config (target_kv_layers={self.target_kv_layers})"
            )
        layouts = {getattr(module, "context_layout", "shared") for module in modules}
        expected = "window_global" if self._two_segment_kv else "shared"
        if layouts != {expected}:
            raise ValueError(
                f"the target KV modules lay the context out as {sorted(layouts)}, but a "
                f"{getattr(self.draft_model.config, 'attention_type', None)} drafter reads it "
                f"as {expected!r}"
            )
        self._index_target_inputs(modules)
        attn = self.draft_model.layers[0].self_attn
        for module in modules:
            mismatch = _target_latent_mismatch(module, attn, self.draft_model.config)
            if mismatch is not None:
                raise ValueError(
                    f"TargetKVLatent(layer={module.layer}) cannot stand in for the drafter's "
                    f"own context latents: {mismatch}"
                )
        self._target_kv_latent_ref = list(modules)

    def attach_attn_diag_teachers(self, modules: List[nn.Module]) -> None:
        """Hand over one frozen ``TargetAttentionTeacher`` per layer in ``target_kv_layers``."""
        if self.target_kv_layers is None:
            raise ValueError("the attention diagnostic compares against target_kv_layers")
        if getattr(self.draft_model.config, "attention_type", None) != "mla":
            raise ValueError("the attention diagnostic reads hy4's MLA (attention_type='mla')")
        if sorted(module.layer for module in modules) != sorted(set(self.target_kv_layers)):
            raise ValueError(
                f"TargetAttentionTeacher layers {[module.layer for module in modules]} do not "
                f"match target_kv_layers={self.target_kv_layers}"
            )
        self._attn_diag_teachers = list(modules)

    def _attn_probe(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor],
    ):
        """This forward's eval-time attention intervention or diagnostic, or ``None`` when off."""
        if (
            self.training
            or (self.attn_diag_blocks <= 0 and not self.attn_oracle)
            or not self._attn_diag_teachers
            or not self._sparse_kv_attention
        ):
            return None
        from angelspec.data.positions import position_recipe_from_config
        from angelspec.models.dflash_attn_diag import AttnDiag, AttnOracle

        # Image spans are only known from the Hy4 flash token layout; provided positions carry none.
        recipe = position_recipe_from_config(self.draft_model.config)
        image_token_ids = (
            (recipe.image_start_token_id, recipe.image_end_token_id, recipe.image_newline_token_id)
            if recipe is not None and recipe.provider == "hy_v4_flash"
            else None
        )
        teachers = {module.layer: module for module in self._attn_diag_teachers}
        teachers = [teachers[layer] for layer in self.target_kv_layers]
        target_hidden = [
            hidden_states_list[self._target_hidden_index[layer]] for layer in self.target_kv_layers
        ]
        if self.attn_oracle:
            return AttnOracle(
                mode=self.attn_oracle,
                layers=self.draft_model.layers,
                teachers=teachers,
                target_hidden=target_hidden,
                input_ids=input_ids,
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                block_size=self.block_size,
                image_token_ids=image_token_ids,
                layer_indices=self.attn_oracle_layers,
            )
        return AttnDiag(
            layers=self.draft_model.layers,
            teachers=teachers,
            names=[f"d{i}-L{layer}" for i, layer in enumerate(self.target_kv_layers)],
            target_hidden=target_hidden,
            input_ids=input_ids,
            loss_mask=loss_mask,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_doc_ids=ctx_doc_ids,
            block_size=self.block_size,
            num_blocks=self.attn_diag_blocks,
            index_topk=self.target_index_topk,
            image_token_ids=image_token_ids,
        )

    def _target_index_candidates(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        """Context candidates from the attached ``TargetIndexer``s, per draft layer.

        Returns per-layer lists of ``[B, n_blocks, L]`` bool tables and ``[B, n_blocks,
        K]`` indices; layers reading the same target layer share one tensor, and a layer
        without a target layer gets ``None`` for both. The table is what ``mask_mod``
        reads, so it is ``None`` when the attention takes the indices directly
        (``_sparse_kv_attention``) and no mask is built. Under USP
        ``hidden_states_list`` is this rank's context shard and ``anchor_positions`` its
        own anchors; candidates are still positions in the whole sequence.
        """
        if not self._target_indexer_ref:
            raise RuntimeError(
                "target_index_layer is set but no TargetIndexer is attached "
                "(DFlashTrainer attaches it in init_model; call attach_target_indexer)"
            )
        from angelspec.models.target.target_indexer import candidates_to_table

        by_layer = {}
        for indexer in self._target_indexer_ref:
            indices = indexer.candidate_indices(
                self._target_inputs(indexer, hidden_states_list),
                input_ids,
                anchor_positions,
                ctx_doc_ids,
                position_ids=position_ids,
                **({"sp_group": self.sp_group} if self.sp_size > 1 else {}),
            )
            table = (
                None
                if self._sparse_kv_attention
                else candidates_to_table(indices, input_ids.shape[1])
            )
            by_layer[indexer.layer] = (table, indices)
        if self._index_union_layers is not None:
            missing = [layer for layer in self._index_union_layers if layer not in by_layer]
            if missing:
                raise RuntimeError(
                    f"target_index_union_layers={self._index_union_layers} missing indexers "
                    f"for {missing}"
                )
            unioned = _union_layer_candidates(
                [by_layer[layer][1] for layer in self._index_union_layers]
            )
            self._index_union_size = _sum_and_count((unioned >= 0).sum(dim=-1)[block_keep_mask])
            table = (
                None
                if self._sparse_kv_attention
                else candidates_to_table(unioned, input_ids.shape[1])
            )
            shared = (table, unioned)
        else:
            self._index_union_size = None
        if not self._target_index_logged:
            self._target_index_logged = True
            if not dist.is_initialized() or dist.get_rank() == 0:
                log_indices = (
                    {"∪": shared[1]}
                    if self._index_union_layers is not None
                    else {layer: indices for layer, (_, indices) in by_layer.items()}
                )
                self._log_target_index(
                    log_indices,
                    input_ids,
                    anchor_positions,
                    block_keep_mask,
                    ctx_doc_ids,
                )
        if self._index_union_layers is not None:
            per_layer = [
                (None, None) if layer is None else shared for layer in self._target_index_layers
            ]
        else:
            per_layer = [
                (None, None) if layer is None else by_layer[layer]
                for layer in self._target_index_layers
            ]
        return [table for table, _ in per_layer], [indices for _, indices in per_layer]

    def _log_target_index(
        self,
        indices_by_layer: dict,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor],
    ) -> None:
        """One-shot candidate stats per target layer, and how much the layers agree."""
        from angelspec.models.target.target_indexer import document_starts

        bsz, seq_len = input_ids.shape
        doc_start = document_starts(ctx_doc_ids, bsz, seq_len, anchor_positions.device)
        visible = anchor_positions - doc_start.gather(1, anchor_positions)
        if not bool(block_keep_mask.any()):
            return

        if self._index_union_layers is not None:
            where = f"union of target layers {self._index_union_layers} at anchor-1"
        else:
            where = "anchor-1"
        for layer, indices in indices_by_layer.items():
            # The indexer's top-k slots are distinct positions or -1, so this counts
            # the same set the table holds. For a layer union the last dim is up to
            # n_layers * topk and the mean is the logged union size.
            picked = (indices >= 0).sum(-1)[block_keep_mask]
            size_name = (
                "union size"
                if self._index_union_layers is not None
                else f"top-{self.target_index_topk}"
            )
            logger.info(
                f"[target index] layer {layer} {size_name} at {where} "
                f"(+ context_local_window={self.context_local_window}): "
                f"{picked.float().mean():.0f} candidates per block over "
                f"{visible[block_keep_mask].float().mean():.0f} visible context tokens; "
                f"{(visible[block_keep_mask] > self.target_index_topk).float().mean():.1%} "
                "of blocks with more visible tokens than a single top-k"
            )
        cut = block_keep_mask & (visible > self.target_index_topk)
        layers = list(indices_by_layer)
        if len(layers) > 1 and bool(cut.any()):
            pairs = [
                f"{a}/{b}="
                f"{_candidate_overlap(indices_by_layer[a], indices_by_layer[b])[cut].mean():.2f}"
                for i, a in enumerate(layers)
                for b in layers[i + 1 :]
            ]
            logger.info(
                "[target index] share of candidates two target layers both pick, over cut "
                f"blocks: {' '.join(pairs)}"
            )

    def _target_kv_context(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        ctx_doc_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Each draft layer's context latent, its target layer's own (``target_kv_layers``).

        ``[B, L, kv_lora_rank + qk_rope_head_dim]`` per layer over the whole sequence;
        layers reading the same target layer share one tensor. Under USP
        ``hidden_states_list`` is this rank's context shard: each rank projects its own
        positions and the latents are gathered, so every rank's anchors can read any key.
        """
        if not self._target_kv_latent_ref:
            raise RuntimeError(
                "target_kv_layers is set but no TargetKVLatent is attached "
                "(DFlashTrainer attaches them in init_model; call attach_target_kv_latents)"
            )
        sp_group = self.sp_group if self.sp_size > 1 else None
        by_layer = {}
        for module in self._target_kv_latent_ref:
            latent = module.latents(
                self._target_inputs(module, hidden_states_list),
                input_ids,
                ctx_doc_ids,
                position_ids=position_ids,
                sp_group=sp_group,
            )
            if sp_group is not None:
                with torch.no_grad():
                    latent = all_gather_seq(latent.unsqueeze(1), sp_group).squeeze(1)
            by_layer[module.layer] = latent
        if not self._target_kv_logged:
            self._target_kv_logged = True
            if not dist.is_initialized() or dist.get_rank() == 0:
                rank = self._target_kv_latent_ref[0].kv_lora_rank
                rms = " ".join(
                    f"{layer}={latent[..., :rank].float().pow(2).mean().sqrt():.3f}"
                    + (
                        f"/{latent[..., rank:].float().pow(2).mean().sqrt():.3f}"
                        if latent.shape[-1] > rank
                        else ""
                    )
                    for layer, latent in by_layer.items()
                )
                logger.info(
                    f"[target kv] draft layers read target layers {self.target_kv_layers}' MLA "
                    f"latents as their context KV; latent / k_pe RMS per target layer: {rms}"
                )
        return [by_layer[layer] for layer in self.target_kv_layers]

    def _index_components(self) -> dict:
        """Candidate-set sizes from the last pass (set in ``_target_index_candidates``):
        ``index_union_size`` for ``target_index_union_layers``."""
        totals = {"index_union_size": self._index_union_size}
        if all(total is None for total in totals.values()):
            return {}
        # Which of them a run has is a config fact, identical on every rank, but the key
        # set handed over is the full one either way: the trainer all_reduces it as a
        # block and drops what no rank counted.
        present = next(total for total in totals.values() if total is not None)
        zero = torch.zeros((), device=present[0].device)
        return {
            "_index": {
                key: totals[key] if totals[key] is not None else (zero, zero)
                for key in INDEX_METRIC_KEYS
            }
        }
