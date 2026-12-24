# SPDX-License-Identifier: Apache-2.0
"""The speculator: vLLM's HYV4 DFly speculator, with a drafter loaded from its own
checkpoint and a block corrected slot by slot with the attentive read.

Everything around the draft forward pass is the built-in DFly machinery and is used as
it is: the query block and its sampling state (``prepare_dfly_inputs``), the KV aliases
and index snapshots of the paired target layers (``HYV4DFlyTargetReuse``), the key lists
(``build_dfly_reuse_indices``), the slot mappings, the CUDA graphs and the draft logits
cache. What this adds is the drafter it loads -- AngelSpec's, in a checkpoint of its
own, with the latent MoE -- and the attentive correction, which reads the context
latents of the drafter's source layer once per slot, where the target cached them.

A slot runs on whichever path is available: ``fused.py``'s kernels, or the modules of
``correction.py``; and a greedy slot takes its token through ``sharded_argmax.py``
instead of gathering the LM head's logits. Both are on by default and off with
``HY4_DFLY2_FUSED_CORRECTION=0`` / ``HY4_DFLY2_SHARDED_ARGMAX=0``; the modules stay in
place as the reference, whose arithmetic the fast paths reproduce.
"""

import os

import torch
from hy4_dfly2 import DRAFT_ARCH, METHOD
from hy4_dfly2.fused import HY4FusedCorrection, IndexedContext
from hy4_dfly2.model import HY4DFly2ForCausalLM
from hy4_dfly2.sharded_argmax import ShardedGreedy
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.hy_v4.common.dfly_target_reuse import HYV4DFlyTargetReuse
from vllm.models.hy_v4.nvidia.dfly_speculator import HYV4DFlySpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)

logger = init_logger(__name__)


class HY4DFly2QueryModel(nn.Module):
    """One draft step: the block's backbone pass, then its slots corrected and
    sampled in turn.

    Replayed as one CUDA graph, so the slot loop is unrolled at capture: every shape
    here is a function of the padded batch and the block width.
    """

    def __init__(self, model: HY4DFly2ForCausalLM, draft_tokens, sample_fn, speculator) -> None:
        super().__init__()
        self.model = model
        self.query_width = model.model.query_width
        self.sample_fn = sample_fn
        self.register_buffer("draft_tokens", draft_tokens, persistent=False)
        # Held outside the module tree: the speculator owns this module.
        self._speculator = [speculator]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        draft = self.model
        width = self.query_width
        batch = active.shape[0]
        embeddings = draft.embed_input_ids(input_ids)
        embeddings[::width] = draft.model.mtp_fusion(embeddings[::width], target_hidden)
        hidden = draft(input_ids=input_ids, positions=positions, inputs_embeds=embeddings)
        hidden = hidden.view(batch, width, -1)
        previous = input_ids.view(batch, width)[:, 0].long()

        speculator = self._speculator[0]
        fused = speculator.fused
        if fused is not None:
            fused.begin(hidden, positions, previous, speculator.indexed_context(batch))
            for step in range(width - 1):
                corrected = fused.slot(step + 1, previous)
                previous = speculator.sample_slot(
                    step, corrected, active, self.draft_tokens[:batch, step]
                )
            return self.draft_tokens[:batch]

        correction = draft.model.hidden_correction
        attention = correction.attention
        rotary = draft.model.layers[0].self_attn.rotary_emb
        state = None
        if attention is not None:
            state = speculator.attentive_context(batch, hidden, positions, previous)

        for step in range(width - 1):
            slot = step + 1
            hidden_norm, inputs = correction.normalized(
                hidden[:, slot], draft.embed_input_ids(previous)
            )
            read = None
            if state is not None:
                read = attention.read(
                    state,
                    inputs,
                    hidden_norm,
                    positions[..., slot::width],
                    slot,
                    rotary,
                )
            corrected = correction.correct(hidden[:, slot], hidden_norm, inputs, read)
            previous = speculator.sample_slot(
                step, corrected, active, self.draft_tokens[:batch, step]
            )
        return self.draft_tokens[:batch]


class HY4DFly2Speculator(HYV4DFlySpeculator):
    draft_model_cls = HY4DFly2ForCausalLM

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.draft_model_config.hf_config.attentive_correction and (
            vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")
        ):
            # It reads the target's MLA latents directly, so it cannot unpack a
            # quantized cache.
            raise ValueError(
                f"the DFly2 attentive correction requires a BF16 MLA KV cache, not "
                f"{vllm_config.cache_config.cache_dtype!r}"
            )
        # The KV cache group of the layer whose context the attentive correction
        # re-reads.
        self._source_group: int | None = None
        # The correction through hy4_dfly2.fused (HY4_DFLY2_FUSED_CORRECTION=0: the
        # modules), and greedy slots without gathering the logits
        # (HY4_DFLY2_SHARDED_ARGMAX=0: gather them).
        self.fused: HY4FusedCorrection | None = None
        self.sharded_greedy: ShardedGreedy | None = None

    def load_draft_model(self, target_model: nn.Module, target_attn_layer_names: set[str]):
        """``HYV4DFlySpeculator.load_draft_model`` for a drafter in its own checkpoint.

        The parent's draft VllmConfig is used as it built it (draft model config,
        TP-local parallel config, forced sparse MQA); only the quantization differs, as
        AngelSpec's drafters are BF16 whatever the target's checkpoint is.
        """
        config = self.attn_vllm_config
        config.quant_config = None
        draft = get_model(
            vllm_config=config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(config),
            prefix="dfly",
        )
        if not isinstance(draft, HY4DFly2ForCausalLM):
            raise TypeError(f"method '{METHOD}' needs a {DRAFT_ARCH} drafter")
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        maybe_share_target_embed(draft, draft.model, language_model.model)
        head = share_target_lm_head(
            draft, get_target_lm_head(target_model, language_model), quantization=None
        )
        if head is None or draft.model.embed_tokens is None:
            raise ValueError("DFly2 requires the target's embedding and LM head")
        if head.weight.dtype != self.dtype or draft.model.embed_tokens.weight.dtype != self.dtype:
            raise ValueError("DFly2 requires BF16 shared embedding and LM head weights")
        draft.logits_processor.head_dtype = self.vllm_config.model_config.head_dtype
        correction = draft.model.hidden_correction
        if correction.attention is not None:
            correction.attention.prepare()
            self._init_fused(draft, correction)
        self._init_sharded_greedy(draft)
        self.reuse = HYV4DFlyTargetReuse(target_model, draft, self.vllm_config, self.attention_cls)
        self.query_model = HY4DFly2QueryModel(draft, self.draft_tokens, self._sample_step, self)
        # The draft's own config, whose index_topk the sparse attention metadata is
        # built from.
        config.model_config.hf_config = draft.config
        config.model_config.hf_text_config = draft.config
        logger.info(
            "HY4 DFly2: %d MoE draft layers, block of %d, TP=%d, target index/KV "
            "layers=%s/%s, context per step=%s+%s, attentive correction=%s, "
            "draft sampling=%s, correction=%s, greedy slots=%s",
            len(draft.model.layers),
            self.num_query_per_req,
            config.parallel_config.tensor_parallel_size,
            draft.config.target_index_layer,
            draft.config.target_kv_layers,
            draft.config.target_index_topk,
            draft.config.context_local_window or 0,
            "on" if correction.attention is not None else "off",
            self.speculative_config.draft_sample_method,
            "fused" if self.fused is not None else "modules",
            "sharded" if self.sharded_greedy is not None else "gathered",
        )
        return draft

    def _init_fused(self, draft: nn.Module, correction: nn.Module) -> None:
        """The correction through the fused kernels, unless it is turned off or this
        drafter does not take that path."""
        if os.environ.get("HY4_DFLY2_FUSED_CORRECTION", "1") == "0":
            return
        rotary = draft.model.layers[0].self_attn.rotary_emb
        reason = HY4FusedCorrection.unsupported(correction, draft.model.embed_tokens, rotary)
        if reason is not None:
            logger.warning("HY4 DFly2: correcting through the modules: %s", reason)
            return
        self.fused = HY4FusedCorrection(
            correction, draft.model.embed_tokens, rotary, max_reqs=self.max_num_reqs
        )

    def _init_sharded_greedy(self, draft: nn.Module) -> None:
        """Greedy slots' tokens without gathering the LM head's logits, unless it is
        turned off or this LM head does not take that path."""
        if os.environ.get("HY4_DFLY2_SHARDED_ARGMAX", "1") == "0":
            return
        reason = ShardedGreedy.unsupported(draft.lm_head, draft.logits_processor)
        if reason is None:
            self.sharded_greedy = ShardedGreedy(draft.lm_head, draft.logits_processor)
        elif get_tensor_model_parallel_world_size() > 1:
            logger.warning("HY4 DFly2: greedy slots gather the logits: %s", reason)

    def sample_slot(
        self,
        step: int,
        hidden: torch.Tensor,
        active: torch.Tensor,
        drafts: torch.Tensor,
    ) -> torch.Tensor:
        """``_sample_step``'s tokens at query offset ``step + 1``, also written into
        ``drafts`` (-1 for an inactive row)."""
        if self.draft_logits is None and self.sharded_greedy is not None:
            return self.sharded_greedy(hidden, active, drafts)
        tokens = self._sample_step(step, hidden)
        drafts.copy_(torch.where(active, tokens, -1))
        return tokens

    def indexed_context(self, batch: int) -> IndexedContext | None:
        """The fused read's context keys where the target cached them: the source
        layer's key list without its block, the block table and the cache it aliases.
        None before the KV cache exists (profiling runs)."""
        if get_forward_context().attn_metadata is None:
            return None
        assert self._source_group is not None
        draft = self.model
        config = draft.config
        source = self._source_index()
        width = draft.model.query_width
        num_context = config.target_index_topk + (config.context_local_window or 0)
        width_kv = config.kv_lora_rank + config.qk_rope_head_dim
        cache = draft.model.layers[source].self_attn.mla_attn.kv_cache
        block_size = self.block_tables.block_sizes[self._source_group]
        if (
            cache.dim() != 3
            or tuple(cache.shape[1:]) != (block_size, width_kv)
            or cache.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"the fused attentive correction reads [blocks, {block_size}, "
                f"{width_kv}] bf16 MLA latents, the cache is {tuple(cache.shape)} "
                f"{cache.dtype}; set HY4_DFLY2_FUSED_CORRECTION=0"
            )
        return IndexedContext(
            draft.model.topk_indices[source][: batch * width : width, :num_context],
            self.block_tables.input_block_tables[self._source_group][:batch],
            cache,
        )

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes,
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        source = self._source_index()
        name = self.model.model.layers[source].self_attn.mla_attn.layer_name
        self._source_group = next(
            gid
            for gid, group in enumerate(kv_cache_config.kv_cache_groups)
            if name in group.layer_names
        )

    def _source_index(self) -> int:
        """The draft layer the attentive correction re-reads (-1: the last one)."""
        layers = len(self.model.model.layers)
        return self.model.config.attentive_correction_source_layer % layers

    def attentive_context(
        self,
        batch: int,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        anchors: torch.Tensor,
    ) -> dict:
        """The attentive read's block state: the source layer's context keys (its key
        list without the block) and their latents in the target cache it aliases, plus
        slot 0's block key from the ``[B]`` anchor tokens.
        """
        draft = self.model
        config = draft.config
        width = draft.model.query_width
        num_context = config.target_index_topk + (config.context_local_window or 0)
        width_kv = config.kv_lora_rank + config.qk_rope_head_dim
        if get_forward_context().attn_metadata is None:
            # Profiling runs, before the KV cache exists: no context keys.
            context = hidden.new_zeros(batch, num_context, width_kv)
            valid = torch.zeros(batch, num_context, dtype=torch.bool, device=hidden.device)
        else:
            assert self._source_group is not None
            source = self._source_index()
            layer = draft.model.layers[source]
            keys = draft.model.topk_indices[source][: batch * width : width, :num_context].long()
            block_table = self.block_tables.input_block_tables[self._source_group][:batch]
            block_size = self.block_tables.block_sizes[self._source_group]
            valid = keys >= 0
            logical = keys.clamp(min=0)
            blocks = block_table.gather(
                1, (logical // block_size).clamp(max=block_table.shape[1] - 1)
            )
            cache = layer.self_attn.mla_attn.kv_cache
            if (
                cache.dim() != 3
                or tuple(cache.shape[1:]) != (block_size, width_kv)
                or not cache.dtype.is_floating_point
            ):
                raise ValueError(
                    f"the attentive correction reads [blocks, {block_size}, "
                    f"{width_kv}] floating-point MLA latents, the cache is "
                    f"{tuple(cache.shape)} {cache.dtype}"
                )
            context = cache[blocks.long(), logical % block_size]

        correction = draft.model.hidden_correction
        hidden_norm, inputs = correction.normalized(hidden[:, 0], draft.embed_input_ids(anchors))
        return correction.attention.begin(
            context,
            valid,
            inputs,
            hidden_norm,
            positions[..., 0::width],
            draft.model.layers[0].self_attn.rotary_emb,
        )
