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

"""DFlash draft initialization, warm starts, and frozen target-side weights."""

import json
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from angelspec.models.draft.dflash import fuse_moe_experts
from angelspec.models.draft.dflash_config import target_layers_per_draft_layer
from angelspec.utils.logging import logger


class DFlashWeightsMixin:
    """Weight loading hooks. The trainer owns ordering, rank guards and FSDP."""

    def _init_draft_attention_from_target(self, draft_model, target_model_path: str) -> None:
        """Copy target layers' ``input_layernorm`` and attention into the drafter
        (``target_attn_init_layers``).

        Rank 0, pre-FSDP, like ``_load_draft_init_weights``, which runs after it and so
        takes precedence; a checkpoint resume overwrites both.
        """
        init_layers = getattr(draft_model.config, "target_attn_init_layers", None)
        if init_layers is None:
            return
        from angelspec.models.target.dsv41_target import (
            init_attention_from_dsv41_target,
            is_dsv41_target,
        )
        from angelspec.models.target.target_attention_init import (
            init_attention_from_target,
        )
        from angelspec.models.target.target_indexer import load_target_config

        layers = target_layers_per_draft_layer(init_layers, len(draft_model.layers))
        if is_dsv41_target(load_target_config(target_model_path)):
            init_attention_from_dsv41_target(draft_model, target_model_path, layers)
        else:
            init_attention_from_target(draft_model, target_model_path, layers)
        logger.info(f"[Rank 0] draft attention initialized from target layers {layers}")

    def _init_draft_hc_from_target(self, draft_model, target_model_path: str) -> None:
        """Start the drafter's mHC mixes as ``target_hc_init_layers``' (rank 0, pre-FSDP)."""
        init_layers = getattr(draft_model.config, "target_hc_init_layers", None)
        if init_layers is None:
            return
        from angelspec.models.target.dsv41_target import init_hc_from_target

        layers = target_layers_per_draft_layer(init_layers, len(draft_model.layers))
        init_hc_from_target(draft_model, target_model_path, layers)
        logger.info(f"[Rank 0] draft mHC mixes initialized from target layers {layers}")

    def _init_draft_mlp_from_target(self, draft_model, target_model_path: str) -> None:
        """Copy target layers' post-attention norm and FFN weights into the drafter.

        ``target_mlp_init_layers`` copies the complete MoE (router, all routed
        experts, shared expert); ``target_mlp_dense_init_layers`` builds each dense
        FFN from the shared expert plus k routed experts. Runs rank-0/pre-FSDP
        before ``draft_init_path`` for the same precedence as target attention
        init, and every copied parameter remains trainable.
        """
        config = draft_model.config
        init_layers = getattr(config, "target_mlp_init_layers", None)
        if init_layers is not None:
            from angelspec.models.target.target_mlp_init import init_mlp_from_target

            layers = target_layers_per_draft_layer(init_layers, len(draft_model.layers))
            experts = init_mlp_from_target(
                draft_model,
                target_model_path,
                layers,
                config.target_mlp_init_experts,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            copied = "all routed experts" if experts is None else f"routed experts {experts}"
            logger.info(
                f"[Rank 0] draft post-attention norms and MoEs initialized from target layers "
                f"{layers}: shared expert, router and {copied}"
            )
        dense_layers = getattr(config, "target_mlp_dense_init_layers", None)
        if dense_layers is not None:
            from angelspec.models.target.target_mlp_init import (
                init_dense_mlp_from_target,
            )

            layers = target_layers_per_draft_layer(dense_layers, len(draft_model.layers))
            experts = init_dense_mlp_from_target(
                draft_model,
                target_model_path,
                layers,
                config.target_mlp_dense_init_experts,
                config.target_mlp_dense_init_routed_scale,
            )
            logger.info(
                f"[Rank 0] draft post-attention norms and dense FFNs initialized from target "
                f"layers {layers}: shared expert + routed experts {experts}"
            )

    def _init_mtp_fusion_from_target(self, draft_model, target_model_path: str) -> None:
        """Copy the target MTP layer's input fusion into the drafter's (``mtp_fusion_init``).

        Rank 0, pre-FSDP, before ``_load_draft_init_weights``: a ``draft_init_path``
        that carries fusion weights takes precedence, and one from a drafter trained
        without the fusion leaves this copy (and the zero gate) in place.
        """
        fusion = getattr(draft_model, "mtp_fusion", None)
        if fusion is None or draft_model.config.mtp_fusion_init != "target":
            return
        from angelspec.models.target.target_mtp_fusion import (
            init_mtp_fusion_from_target,
        )

        init_mtp_fusion_from_target(fusion, target_model_path)
        logger.info("[Rank 0] draft MTP fusion initialized from the target's MTP layer")

    def _load_draft_init_weights(self, draft_model) -> Optional[list]:
        """Seed the drafter from ``args.draft_init_path`` (rank 0, pre-FSDP); returns the
        drafter's keys the load left at init, or ``None`` without a ``draft_init_path``.

        An HF-style directory of the drafter's OWN weights — a previous run
        exported by ``tools/convert_to_hf.py`` (safetensors), an ``hf_final``
        dir written by ``save_draft_model_for_serving`` (.bin), or a released
        drafter whose keys sit under ``model.`` with its MoE stored per expert.
        Distinct from ``load_path``, which is a DCP training checkpoint
        (step + optimizer + LR).

        Runs before ``apply_fsdp2``, so rank 0's ``state_dict()`` is what
        ``fsdp2_load_full_state_dict`` broadcasts to every rank. ``strict=False``
        because a warm start is legitimately partial in both directions: the MTP
        head carries no ``context_proj`` / ``hidden_correction`` (those keep
        their init), and a drafter trained with ``enable_hidden_correction`` has
        correction weights this config may not declare (those are dropped).
        """
        init_path = getattr(self.args, "draft_init_path", None)
        if not init_path:
            return None

        path = Path(init_path).expanduser()
        shards = None
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index_file = path / index_name
            if index_file.exists():
                with open(index_file) as f:
                    shards = sorted(set(json.load(f)["weight_map"].values()))
                break
        if shards is None:
            for single_name in ("model.safetensors", "pytorch_model.bin"):
                if (path / single_name).exists():
                    shards = [single_name]
                    break
        if shards is None:
            raise FileNotFoundError(
                f"draft_init_path={init_path} has no "
                "model.safetensors(.index.json) or pytorch_model.bin(.index.json)"
            )

        state = {}
        for shard in shards:
            if shard.endswith(".safetensors"):
                from safetensors.torch import load_file

                state.update(load_file(str(path / shard)))
            else:
                state.update(torch.load(str(path / shard), map_location="cpu", weights_only=True))
        if state and all(key.startswith("model.") for key in state):
            state = {key[len("model.") :]: value for key, value in state.items()}
        state = fuse_moe_experts(state)

        offline = bool(getattr(self.args, "offline_manifest_path", None))
        file_embedding = state.pop("embed_tokens.weight", None)
        target_embedding = draft_model.embed_tokens.weight
        if file_embedding is not None and not torch.equal(
            file_embedding.to(target_embedding.dtype), target_embedding
        ):
            if offline:
                raise ValueError("Offline warm-start embedding differs from frozen target")
            logger.warning(
                f"[Rank 0] draft init: {path} carries an embed_tokens that differs from the "
                "current target's; keeping the target's"
            )
        conf_head = getattr(draft_model, "confidence_head", None)
        lc = getattr(draft_model, "logit_correction", None)
        if (
            conf_head is not None
            and getattr(draft_model, "confidence_head_with_lc", False)
            and lc is not None
        ):
            conf_key = "confidence_head.proj.weight"
            conf_weight = state.get(conf_key)
            if (
                conf_weight is not None
                and conf_weight.ndim == 2
                and conf_weight.size(0) == conf_head.proj.weight.size(0)
                and conf_head.proj.weight.size(1) - conf_weight.size(1) == lc.rank
            ):
                state[conf_key] = torch.cat(
                    [conf_weight, conf_weight.new_zeros(conf_weight.size(0), lc.rank)],
                    dim=1,
                )
                logger.info(
                    f"[Rank 0] draft init: zero-extended {conf_key} from "
                    f"{tuple(conf_weight.shape)} to {tuple(state[conf_key].shape)} "
                    f"(+{lc.rank} cols for confidence_head_with_lc=True)"
                )
        missing, unexpected = draft_model.load_state_dict(state, strict=False)
        missing = [k for k in missing if k != "embed_tokens.weight"]
        if offline and (missing or unexpected):
            raise RuntimeError(
                f"Offline warm start must match the draft exactly: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        logger.info(
            f"[Rank 0] draft init from {path}: loaded {len(state)} tensors "
            f"({len(missing)} left at init, {len(unexpected)} ignored)"
        )
        if missing:
            logger.info(f"[Rank 0] draft init: kept init values for {sorted(missing)}")
        if unexpected:
            logger.warning(f"[Rank 0] draft init: ignored unexpected keys {sorted(unexpected)}")
        return list(missing)

    def _init_attentive_correction(self, draft_model, init_missing: Optional[list]) -> None:
        """Start the attentive correction reading the context like its source draft layer's
        attention (``attentive_correction``), unless ``draft_init_path`` carried it.

        Rank 0, pre-FSDP, after ``_load_draft_init_weights``, so it copies the layer as it
        stands by then: the target's attention on a fresh run under
        ``target_attn_init_layers``, the warm start's otherwise. A warm start that lacks
        only block-read parameters gets just those: without the block keys
        (``attentive_correction_block_keys``) the whole block read; with them, the closed
        gate if the gated read's gate is missing, and the block read's own kv_b
        (``attentive_correction_block_kv_b='separate'``) as the loaded kv_b_proj if it is.
        A checkpoint resume overwrites it.
        """
        correction = getattr(draft_model, "hidden_correction", None)
        attention = getattr(correction, "attention", None)
        if attention is None:
            return
        prefix = "hidden_correction.attention."
        missing = (
            None if init_missing is None else {k for k in init_missing if k.startswith(prefix)}
        )
        if missing is not None and not missing:
            logger.info("[Rank 0] attentive correction: loaded from draft_init_path")
            return
        from angelspec.models.draft.adapters import dsv41_attentive_correction
        from angelspec.models.heads import attentive_correction

        dsv41 = isinstance(attention, dsv41_attentive_correction.DSV41AttentiveCorrection)
        initializers = dsv41_attentive_correction if dsv41 else attentive_correction
        layer = draft_model.config.attentive_correction_source_layer % len(draft_model.layers)
        source = draft_model.layers[layer].self_attn
        kv_in = "hidden half of kv_in" if attention.block_kv_in_embed else "kv_in"
        names = set() if missing is None else {k[len(prefix) :] for k in missing}
        kv_b = {n for n in names if n.startswith("block_kv_b_proj.")}
        gate = {n for n in names if n.startswith("block_")} - kv_b
        keys = {n for n in names if n.startswith(("kv_in.", "kv_a_layernorm.", "kv_norm."))}
        if missing is not None and names == keys | gate | kv_b:
            if keys:
                initializers.init_block_keys_from_attention(attention, source)
                started = (
                    f"block keys as draft layer {layer}'s "
                    f"{'wkv' if dsv41 else 'kv_a_proj_with_mqa'} ({kv_in})"
                    + (", gate at zero" if attention.block_gated else "")
                    + (", own kv_b as kv_b_proj" if attention.block_kv_b_separate else "")
                )
            else:
                parts = []
                if gate:
                    initializers.init_block_gate_from_attention(attention, source)
                    parts.append(f"block gate at zero and block sink as draft layer {layer}'s")
                if kv_b:
                    attentive_correction.init_block_kv_b(attention)
                    parts.append("the block read's own kv_b as the loaded kv_b_proj")
                started = ", ".join(parts)
            logger.info(f"[Rank 0] attentive correction: loaded from draft_init_path, {started}")
            return
        initializers.init_from_attention(attention, source)
        copied, zeroed = (
            ("hidden half of q_in, q_norm, wq_b, wo_a, sink", "wo_b")
            if dsv41
            else ("hidden half of q_in, q_b, kv_b, sink", "o_proj")
        )
        logger.info(
            f"[Rank 0] attentive correction starts as draft layer {layer}'s attention "
            f"({copied}"
            + (f", {kv_in} for the block keys" if attention.block_keys else "")
            + f"), previous-token halves, {zeroed}"
            + (" and the block gate" if attention.block_gated else "")
            + " at zero"
            + ("; the block read's own kv_b as kv_b" if attention.block_kv_b_separate else "")
        )

    # ------------------------------------------------------------------
    # Target LM head (same as Eagle3Trainer)
    # ------------------------------------------------------------------

    def _mtp_fusion_on(self) -> bool:
        """Whether the drafter fuses the target's final hidden into its block input."""
        draft_model = getattr(getattr(self, "dflash", None), "draft_model", None)
        return getattr(draft_model, "mtp_fusion", None) is not None

    def _init_target_lm_head(self, target_model_path: str) -> None:
        from angelspec.models.target.target_utils import TargetLMHead

        # KL/LK distillation needs the target's final RMSNorm to normalise the
        # (pre-norm) last_hidden_states from mooncake before the lm_head, and the MTP
        # fusion reads them through it. Skipped for the base CE path (load_norm=False →
        # norm=None → target_norm=None).
        load_norm = (
            self._distill_enabled
            or self.l1_loss_alpha > 0
            or self.dflash._extra_distill_needed()
            or (self.args.dflash_opd_enabled and self.args.dflash_opd_backend == "branch_requests")
            or self._mtp_fusion_on()
        )

        from angelspec.utils.hf_config_registry import register_extra_hf_configs

        register_extra_hf_configs()

        if dist.get_rank() == 0:
            self.target_lm_head = TargetLMHead.from_pretrained(
                model_path=target_model_path,
                lm_head_key=getattr(self.args, "lm_head_key", "lm_head.weight"),
                norm_key=getattr(self.args, "norm_key", "model.norm.weight"),
                load_norm=load_norm,
                device="cuda",
                dtype=torch.bfloat16,
                trust_remote_code=getattr(self.args, "trust_remote_code", True),
            )
            logger.info(
                f"[Rank 0] TargetLMHead loaded from {target_model_path} "
                f"(load_norm={load_norm}, norm={'yes' if self.target_lm_head.norm is not None else 'no'})"
            )
        else:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                target_model_path,
                trust_remote_code=getattr(self.args, "trust_remote_code", True),
            )
            self.target_lm_head = TargetLMHead(config)
            if load_norm:
                # Build the empty norm structure on non-rank-0 so parameter counts
                # match before the broadcast sync below.
                self.target_lm_head._init_norm_structure()
            self.target_lm_head.to(device="cuda", dtype=torch.bfloat16)
            self.target_lm_head.eval()
            self.target_lm_head.requires_grad_(False)

        dist.barrier()

        for param in self.target_lm_head.parameters():
            dist.broadcast(param.data, src=0)

        logger.info(f"[Rank {self.dp_rank}] TargetLMHead initialized and synced")

    def _target_reuse(self, target_model_path: str):
        if hasattr(self, "_reuse"):
            return self._reuse
        from angelspec.models.target.dsv41_target import (
            DSV41TargetReuse,
            is_dsv41_target,
        )
        from angelspec.models.target.glm53_target import (
            Glm53TargetReuse,
            is_glm53_target,
        )
        from angelspec.models.target.target_indexer import load_target_config

        target = load_target_config(target_model_path)
        cls = (
            DSV41TargetReuse
            if is_dsv41_target(target)
            else Glm53TargetReuse if is_glm53_target(target) else None
        )
        reuse = None
        if cls is not None:
            config = self.draft_model.config
            num_layers = config.num_hidden_layers
            kv_layers = target_layers_per_draft_layer(
                getattr(config, "target_kv_layers", None), num_layers
            )
            union_layers = getattr(config, "target_index_union_layers", None)
            if union_layers is not None:
                # Score only the union set; every draft layer then reads that shared pick.
                index_layers = list(dict.fromkeys(int(x) for x in union_layers))
            else:
                index_layers = [
                    layer
                    for layer in target_layers_per_draft_layer(
                        getattr(config, "target_index_layer", None), num_layers
                    )
                    or []
                    if layer is not None
                ]
            build = cls.from_pretrained if dist.get_rank() == 0 else cls.from_config
            reuse = build(
                target_model_path,
                kv_layers or [],
                index_layers,
                int(config.target_index_topk) if index_layers else None,
                device="cuda",
            )
            dist.barrier()
            for param in reuse.parameters():
                dist.broadcast(param.data, src=0)
        self._reuse = reuse
        return reuse

    def _init_target_indexer(self, target_model_path: str) -> None:
        """Frozen target-layer indexers for drafters with ``target_index_layer`` set.

        One per distinct target layer: rank 0 reads the eight tensors each needs and
        broadcasts them, like the LM head. The wrapper only keeps references, so the
        weights stay out of FSDP and out of the drafter's checkpoints.
        """
        config = self.draft_model.config
        index_layer = getattr(config, "target_index_layer", None)
        if index_layer is None:
            return
        reuse = self._target_reuse(target_model_path)
        if reuse is not None:
            self.target_indexers = reuse.indexers()
            self.dflash.attach_target_indexers(self.target_indexers)
            logger.info(
                f"[Rank {self.dp_rank}] {type(reuse).__name__} indexers (target layers "
                f"{reuse.index_layers}, top-{reuse.topk}) attached"
            )
            return
        from angelspec.models.target.target_indexer import TargetIndexer

        topk = int(config.target_index_topk)
        union_layers = getattr(config, "target_index_union_layers", None)
        if union_layers is not None:
            layers = list(dict.fromkeys(int(x) for x in union_layers))
        else:
            layers = list(
                dict.fromkeys(
                    layer
                    for layer in target_layers_per_draft_layer(
                        index_layer, config.num_hidden_layers
                    )
                    if layer is not None
                )
            )
        build = (
            TargetIndexer.from_pretrained if dist.get_rank() == 0 else TargetIndexer.from_config
        )
        indexers = [build(target_model_path, layer, topk, device="cuda") for layer in layers]

        dist.barrier()
        for indexer in indexers:
            for param in indexer.parameters():
                dist.broadcast(param.data, src=0)

        self.target_indexers = indexers
        self.dflash.attach_target_indexers(indexers)
        logger.info(
            f"[Rank {self.dp_rank}] TargetIndexer (target layers {layers}, top-{topk}) "
            "initialized and synced"
        )

    def _init_target_kv_latents(self, target_model_path: str) -> None:
        """Frozen target-layer MLA latent projections for drafters with ``target_kv_layers``
        set, one per distinct target layer, loaded and synced like the indexers."""
        config = self.draft_model.config
        kv_layers = getattr(config, "target_kv_layers", None)
        if kv_layers is None:
            return
        reuse = self._target_reuse(target_model_path)
        if reuse is not None:
            self.target_kv_latents = reuse.kv_modules()
            self.dflash.attach_target_kv_latents(self.target_kv_latents)
            logger.info(
                f"[Rank {self.dp_rank}] {type(reuse).__name__} KV (target layers "
                f"{reuse.kv_layers}) attached"
            )
            return
        from angelspec.models.target.target_kv_latent import TargetKVLatent

        layers = list(
            dict.fromkeys(target_layers_per_draft_layer(kv_layers, config.num_hidden_layers))
        )
        build = (
            TargetKVLatent.from_pretrained if dist.get_rank() == 0 else TargetKVLatent.from_config
        )
        modules = [build(target_model_path, layer, device="cuda") for layer in layers]

        dist.barrier()
        for module in modules:
            for param in module.parameters():
                dist.broadcast(param.data, src=0)

        self.target_kv_latents = modules
        self.dflash.attach_target_kv_latents(modules)
        logger.info(
            f"[Rank {self.dp_rank}] TargetKVLatent (target layers {layers}) initialized and synced"
        )

    def _init_attn_diag_teachers(self, target_model_path: str) -> None:
        """Frozen target attention copies for the eval-time attention diagnostic
        (``dflash_attn_diag_blocks``) or intervention (``dflash_attn_oracle``), one per
        target layer in ``target_kv_layers``, loaded and synced like the indexers."""
        if self.dflash.attn_diag_blocks <= 0 and not self.dflash.attn_oracle:
            return
        config = self.draft_model.config
        kv_layers = getattr(config, "target_kv_layers", None)
        if kv_layers is None:
            raise ValueError(
                "dflash_attn_diag_blocks / dflash_attn_oracle compare against "
                "target_kv_layers; set them"
            )
        from angelspec.models.target.target_attention_init import TargetAttentionTeacher

        layers = list(
            dict.fromkeys(target_layers_per_draft_layer(kv_layers, config.num_hidden_layers))
        )
        if dist.get_rank() == 0:
            modules = [
                TargetAttentionTeacher.from_pretrained(target_model_path, config, layer)
                for layer in layers
            ]
        else:
            modules = [TargetAttentionTeacher.from_config(config, layer) for layer in layers]

        dist.barrier()
        for module in modules:
            for param in module.parameters():
                dist.broadcast(param.data, src=0)

        self.dflash.attach_attn_diag_teachers(modules)
        if self.dflash.attn_oracle:
            logger.info(
                f"[Rank {self.dp_rank}] attention oracle '{self.dflash.attn_oracle}' in draft "
                f"layers {self.dflash.attn_oracle_layers or 'all'} from target layers {layers}"
            )
        else:
            logger.info(
                f"[Rank {self.dp_rank}] attention diagnostic: {self.dflash.attn_diag_blocks} "
                f"blocks per sample against target layers {layers}"
            )
