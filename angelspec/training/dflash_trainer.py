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

"""DFlash trainer — extends Trainer with DFlash-specific model init, forward, and metrics."""

import json
import math
import time
from argparse import Namespace
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from angelspec.models.dflash import DFlashModel
from angelspec.models.draft.auto import AutoDraftModel
from angelspec.models.draft.dflash_config import DFlashConfig
from angelspec.training import checkpoint
from angelspec.training.dflash_batch import DFlashBatchMixin
from angelspec.training.dflash_metrics import DFlashMetricsMixin
from angelspec.training.dflash_weights import DFlashWeightsMixin
from angelspec.training.dfly_opd import DFlashOPDMixin
from angelspec.training.fsdp import (
    apply_fsdp2,
    enable_dflash_activation_checkpointing,
    fsdp2_load_full_state_dict,
    fused_expert_shard_units,
)
from angelspec.training.optimizer import BF16Optimizer, moe_lr_scales, muon_head_rows
from angelspec.training.trainer import Trainer
from angelspec.utils.distributed import get_gloo_group
from angelspec.utils.logging import logger


class DFlashTrainer(
    DFlashOPDMixin, DFlashBatchMixin, DFlashWeightsMixin, DFlashMetricsMixin, Trainer
):
    """DFlash-specific trainer.

    Extends ``Trainer`` with DFlash model initialisation (dual-source KV draft model),
    forward/backward with anchor sampling + block-causal mask, and metric aggregation.
    """

    def __init__(self, args: Namespace):
        super().__init__(args)
        self.target_lm_head: Optional[torch.nn.Module] = None
        self.num_target_layers = getattr(args, "dflash_num_target_layers", None) or 5
        # vllm hands the target's final layer over as last_hidden_states rather
        # than inside the concatenated aux hiddens (set by train_entry).
        self.final_layer_from_last_hidden = bool(
            getattr(args, "dflash_final_layer_from_last_hidden", False)
        )
        self.block_size = getattr(args, "dflash_block_size", 16)
        self.num_anchors = getattr(args, "dflash_num_anchors", 512)
        self.loss_decay_gamma = getattr(args, "dflash_loss_decay_gamma", 7.0)
        self.fp32_lm_head = getattr(args, "dflash_fp32_lm_head", True)
        # Intra-block attention direction (dflash / dfly / dspark / dflare share
        # this). False => block-bidirectional (legacy); True => intra-block
        # causal (required for USP long-context training).
        self.causal_attn = bool(getattr(args, "dflash_causal_attn", False))
        # Unified loss architecture: objective (decay / D-PACE) + optional
        # CE-side distillation (L1 / top-K KL / LK). Defaults reproduce the
        # legacy decay CE baseline (ce_loss_alpha=1.0, all distill weights 0).
        self.loss_objective = getattr(args, "dflash_loss_objective", "decay")
        self.dpace_alpha = getattr(args, "dflash_dpace_alpha", 0.5)
        self.ce_loss_alpha = getattr(args, "dflash_ce_loss_alpha", 1.0)
        self.l1_loss_alpha = getattr(args, "dflash_l1_loss_alpha", 0.0)
        self.kl_loss_weight = float(getattr(args, "dflash_kl_loss_weight", 0.0))
        self.kl_topk = int(getattr(args, "dflash_kl_topk", 10))
        self.lk_loss_weight = float(getattr(args, "dflash_lk_loss_weight", 0.0))
        self.lk_loss_type = str(getattr(args, "dflash_lk_loss_type", "hybrid"))
        self.lk_eta = float(getattr(args, "dflash_lk_eta", 3.0))
        # Independent e2e multi-step TV loss (added on top; not KL/LK-exclusive).
        self.e2e_tv_loss_weight = float(getattr(args, "dflash_e2e_tv_loss_weight", 0.0))
        # Vocab-dim chunk size for the e2e-TV streaming softmax+min. 0 => defer
        # to env var / model default (see DFlashModel._compute_e2e_tv_loss).
        _e2e_tv_chunk = int(getattr(args, "dflash_e2e_tv_vocab_chunk", 0) or 0)
        self.e2e_tv_vocab_chunk = _e2e_tv_chunk if _e2e_tv_chunk > 0 else None
        # Path selector K-way CE weight. Only takes effect when the draft config
        # sets enable_path_selector (the head has to exist to be trained).
        self.path_selector_loss_alpha = float(
            getattr(args, "dflash_path_selector_loss_alpha", 1.0)
        )
        # Whether the selector's label follows the unary head onto the target's
        # argmax once KL/LK replaces the corpus CE (see DFlashModel.forward).
        self.path_selector_teacher_labels = bool(
            getattr(args, "dflash_path_selector_teacher_labels", True)
        )
        # Whether the selector's K-way CE rides decay / D-PACE position weights.
        self.path_selector_objective_weighting = bool(
            getattr(args, "dflash_path_selector_objective_weighting", True)
        )
        self._lk_enabled = self.lk_loss_weight > 0.0
        self._kl_enabled = (not self._lk_enabled) and self.kl_loss_weight > 0.0
        # KL/LK/e2e_tv share the teacher-logit path. L1 projects the aligned
        # teacher states separately and applies the target norm when available.
        self._distill_enabled = (
            self._lk_enabled or self._kl_enabled or self.e2e_tv_loss_weight > 0.0
        )
        # Rolling window of the top-5 candidate-layer set for the gated_sum layer
        # selection run; drives the topk_jaccard / backbone_size early-stop signals.
        self._gate_topk_window: deque = deque(maxlen=10)

    # ------------------------------------------------------------------
    # Model-build seams (overridable by DFlash-family subclasses)
    # ------------------------------------------------------------------

    def _build_draft_model(self, config):
        model_cls = AutoDraftModel.resolve_model_class(config, family=DFlashConfig)
        return model_cls(config)

    def _common_wrapper_kwargs(self) -> dict:
        """Shared training options only; family-specific heads and diagnostics stay local."""
        usp = getattr(self.args, "attention_backend", None) == "usp"
        sp_size = self._sp_size() if usp else 1
        sp_rank = self._sp_rank()
        causal_attn = self.causal_attn
        self._log_usp_model_config(sp_size=sp_size, sp_rank=sp_rank, causal_attn=causal_attn)
        return dict(
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            loss_decay_gamma=self.loss_decay_gamma,
            fp32_lm_head=self.fp32_lm_head,
            gate_entropy_weight=getattr(self.args, "dflash_gate_entropy_weight", 0.0),
            loss_objective=self.loss_objective,
            dpace_alpha=self.dpace_alpha,
            ce_loss_alpha=self.ce_loss_alpha,
            l1_loss_alpha=self.l1_loss_alpha,
            kl_loss_weight=self.kl_loss_weight,
            kl_topk=self.kl_topk,
            lk_loss_weight=self.lk_loss_weight,
            lk_loss_type=self.lk_loss_type,
            lk_eta=self.lk_eta,
            e2e_tv_loss_weight=self.e2e_tv_loss_weight,
            e2e_tv_vocab_chunk=self.e2e_tv_vocab_chunk,
            loss_checkpoint_chunks=getattr(self.args, "dflash_loss_checkpoint_chunks", False),
            path_selector_loss_alpha=self.path_selector_loss_alpha,
            path_selector_teacher_labels=self.path_selector_teacher_labels,
            path_selector_objective_weighting=self.path_selector_objective_weighting,
            sp_size=sp_size,
            sp_rank=sp_rank,
            sp_group=self.sp_group,
            causal_attn=causal_attn,
        )

    def _build_training_wrapper(self, draft_model):
        return DFlashModel(
            draft_model=draft_model,
            **self._common_wrapper_kwargs(),
            attn_diag_blocks=int(getattr(self.args, "dflash_attn_diag_blocks", 0) or 0),
            attn_oracle=getattr(self.args, "dflash_attn_oracle", "") or "",
            attn_oracle_layers=getattr(self.args, "dflash_attn_oracle_layers", None),
            hc_topk_diag=getattr(self.args, "dflash_hc_topk_diag", None),
            eval_accept_temperature=getattr(self.args, "dflash_eval_accept_temperature", None),
            attentive_correction_eval_off=bool(getattr(self.args, "dflash_acorr_eval_off", False)),
        )

    def init_model(
        self,
        draft_model_config,
        target_model_path: str,
        mooncake_config=None,
    ) -> int:
        if mooncake_config is not None:
            from angelspec.transfer.mooncake.utils import (
                check_mooncake_master_available,
            )

            check_mooncake_master_available(
                mooncake_config.master_server_address, mooncake_config.metadata_server
            )

        init_context = self._get_init_weight_context_manager()

        with init_context():
            if isinstance(draft_model_config, str):
                config = DFlashConfig.from_pretrained(draft_model_config)
            elif isinstance(draft_model_config, dict):
                config = DFlashConfig(**draft_model_config)
            elif isinstance(draft_model_config, DFlashConfig):
                config = draft_model_config
            else:
                raise TypeError(
                    f"Unsupported draft_model_config type: {type(draft_model_config).__name__}. "
                    f"Expected str, dict, or DFlashConfig."
                )

            from angelspec.training.position_config import configure_draft_positions

            configure_draft_positions(config, target_model_path)
            if not hasattr(config, "num_target_layers") or config.num_target_layers is None:
                config.num_target_layers = self.num_target_layers
            if not hasattr(config, "target_hidden_size") or config.target_hidden_size is None:
                config.target_hidden_size = config.hidden_size
            if (
                not hasattr(config, "target_num_hidden_layers")
                or config.target_num_hidden_layers is None
            ):
                from transformers import AutoConfig

                target_config = AutoConfig.from_pretrained(
                    target_model_path,
                    trust_remote_code=getattr(self.args, "trust_remote_code", True),
                )
                config.target_num_hidden_layers = target_config.num_hidden_layers

            # A complete five-layer HYV4 MoE has 8.34B FFN parameters.  Building
            # rank 0 in fp32 only to copy bf16 target tensors and cast the whole
            # model afterwards needlessly peaks around 50 GB of host memory.
            # Construct this target-initialized variant directly in bf16; non-rank-0
            # construction is on meta and does not allocate either way.
            direct_bf16 = (
                dist.get_rank() == 0
                and getattr(config, "draft_mlp_type", "dense") == "moe"
                and getattr(config, "target_mlp_init_layers", None) is not None
            )
            previous_dtype = torch.get_default_dtype()
            if direct_bf16:
                torch.set_default_dtype(torch.bfloat16)
            try:
                draft_model = self._build_draft_model(config)
            finally:
                if direct_bf16:
                    torch.set_default_dtype(previous_dtype)

        if dist.get_rank() == 0:
            draft_model.load_embedding(
                target_model_path,
                embedding_key=getattr(self.args, "embedding_key", "model.embed_tokens.weight"),
            )
            self._init_draft_attention_from_target(draft_model, target_model_path)
            self._init_draft_mlp_from_target(draft_model, target_model_path)
            self._init_draft_hc_from_target(draft_model, target_model_path)
            self._init_mtp_fusion_from_target(draft_model, target_model_path)
            init_missing = self._load_draft_init_weights(draft_model)
            self._init_attentive_correction(draft_model, init_missing)

        draft_model.freeze_embedding()
        draft_model = draft_model.to(torch.bfloat16)
        self._moe_aux_metrics: dict = {}
        if getattr(config, "moe_aux_free_bias_update", False):
            # Module.to(bf16) also casts floating buffers. Counts and their EMA
            # are controller state and must remain fp32.
            from angelspec.models.draft.mtp import Hy3MoE

            for module in draft_model.modules():
                if isinstance(module, Hy3MoE) and module.aux_free_bias_update:
                    module._expert_load_counts.data = module._expert_load_counts.data.float()
                    module.expert_load_ema.data = module.expert_load_ema.data.float()

        if getattr(self.args, "gradient_checkpointing", False):
            enable_dflash_activation_checkpointing(draft_model)
            logger.info(
                "DFlash gradient checkpointing on: %d decoder layers, non-reentrant",
                len(draft_model.layers),
            )

        dist.barrier(group=get_gloo_group())

        frozen_count = sum(p.numel() for p in draft_model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in draft_model.parameters() if p.requires_grad)
        logger.info(
            f"[Rank {self.dp_rank}] DFlash draft model: {trainable_count:,} trainable, "
            f"{frozen_count:,} frozen (embedding) parameters"
        )

        dflash_model = self._build_training_wrapper(draft_model)

        full_state = dflash_model.state_dict() if dist.get_rank() == 0 else {}

        # USP FULL_SHARD must use the HSDP mesh, not draft_dp. draft_dp is a
        # 1D slice of same-SP ranks, so wrapping on it creates one independent
        # FSDP replica per SP rank: grads never SUM across the sequence split
        # and the copies diverge after the first step. fsdp_mesh puts SP on the
        # HSDP replicate axis; trainer.mul_(sp_size) then turns that mean into
        # the SP-SUM the DFlash loss contract needs (same as MTP).
        dflash_model = apply_fsdp2(
            dflash_model,
            mesh=self.fsdp_mesh,
            cpu_offload=self.fsdp_cpu_offload,
            args=self.args,
            modules_to_shard=[
                *fused_expert_shard_units(draft_model),
                *draft_model.layers,
            ],
        )

        dflash_model = fsdp2_load_full_state_dict(
            dflash_model,
            full_state,
            self.fsdp_mesh,
            cpu_offload=True if self.fsdp_cpu_offload else None,
        )

        if getattr(self.args, "compile_model", False):
            logger.info("Compiling DFlash model with torch.compile (inductor backend)")
            dflash_model = torch.compile(dflash_model)

        self.model = dflash_model
        # Unwrap torch.compile and/or DDP module wrappers to access underlying DFlashModel
        _unwrapped = getattr(self.model, "_orig_mod", self.model)  # torch.compile
        self.dflash = getattr(_unwrapped, "module", _unwrapped)  # DDP/replicate
        self.draft_model = self.dflash.draft_model

        total_steps = self.args.lr_total_steps
        decay_style = getattr(self.args, "lr_decay_style", "cosine")
        warmup_ratio = getattr(self.args, "warmup_ratio", 0.1)

        moe_scale = float(getattr(self.args, "moe_lr_scale", 1.0))
        router_scale = getattr(self.args, "moe_router_lr_scale", None)
        router_scale = moe_scale if router_scale is None else float(router_scale)
        self._moe_lr_scales = (moe_scale, router_scale)
        lr_scales = {}
        if self._moe_lr_scales != (1.0, 1.0):
            lr_scales = moe_lr_scales(self.draft_model, moe_scale, router_scale)
            if not lr_scales:
                raise ValueError("moe_lr_scale is set but the draft has no MoE FFN")

        self.optimizer = BF16Optimizer(
            self.draft_model,
            lr=self.args.learning_rate,
            weight_decay=getattr(self.args, "weight_decay", 0.0),
            max_grad_norm=self.args.max_grad_norm,
            warmup_ratio=warmup_ratio,
            total_steps=total_steps,
            decay_style=decay_style if decay_style != "WSD" else "cosine",
            min_lr=getattr(self.args, "min_lr", 0.0),
            betas=(
                getattr(self.args, "adam_beta1", 0.9),
                getattr(self.args, "adam_beta2", 0.999),
            ),
            optimizer_type=getattr(self.args, "optimizer_type", "adamw"),
            muon_momentum=getattr(self.args, "muon_momentum", 0.95),
            muon_nesterov=getattr(self.args, "muon_nesterov", True),
            muon_ns_steps=getattr(self.args, "muon_ns_steps", 5),
            muon_matched_adamw_rms=getattr(self.args, "muon_matched_adamw_rms", 0.2),
            muon_weight_decay=getattr(self.args, "muon_weight_decay", None),
            lr_scales=lr_scales,
            muon_per_expert=getattr(self.args, "muon_per_expert", True),
            muon_head_rows=(
                muon_head_rows(self.draft_model)
                if getattr(self.args, "muon_per_head", True)
                else None
            ),
        )

        if decay_style == "WSD" and total_steps:
            from angelspec.training.lr_scheduler import LRSchedulerWithWarmup

            wsd_ratio = getattr(self.args, "wsd_decay_ratio", 0.2)
            self.optimizer.scheduler = LRSchedulerWithWarmup(
                self.optimizer.optimizer,
                max_lr=self.args.learning_rate,
                total_steps=total_steps,
                warmup_steps=int(warmup_ratio * total_steps),
                decay_style="WSD",
                min_lr=getattr(self.args, "min_lr", 0.0),
                wsd_decay_steps=int(wsd_ratio * total_steps),
                # The config always defines wsd_decay_style, as None when unset.
                wsd_decay_style=getattr(self.args, "wsd_decay_style", None)
                or getattr(self.args, "lr_wsd_decay_style", None)
                or "cosine",
            )

        self.lr_scheduler = self.optimizer.lr_scheduler

        checkpoint_payload = checkpoint.load(self)
        checkpoint.finalize_load(self, checkpoint_payload)

        self._init_target_lm_head(target_model_path)
        self._init_target_indexer(target_model_path)
        self._init_target_kv_latents(target_model_path)
        self._init_attn_diag_teachers(target_model_path)

        if self.target_lm_head is None:
            raise ValueError(
                "target_lm_head is required but was None. Ensure _init_target_lm_head succeeded."
            )
        self.target_lm_head_weight = self.target_lm_head.lm_head.weight

        self.prof.on_init_end()

        logger.info(f"[Rank {self.dp_rank}] DFlash model initialized with FSDP2")

        return 0

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    def _forward(
        self, batch: dict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        model_inputs = self._prepare_dflash_batch(batch)
        input_ids = model_inputs["input_ids"]
        opd_on = bool(self.score_engine) and getattr(self.args, "dflash_opd_enabled", False)
        # Warm the verify engine's prefix cache with this trunk while the draft
        # forward runs (no-op unless the branch backend is selected).
        self._prime_branch_opd(batch, input_ids)
        draft_kwargs = (
            {"opd_on_policy_prev": True}
            if opd_on and getattr(self.args, "dflash_opd_on_policy_prev", False)
            else {}
        )
        out = self.model(**model_inputs, return_draft=opd_on, **draft_kwargs)
        if opd_on:
            (
                loss,
                accuracy,
                loss_per_position,
                acc_per_position,
                count_per_position,
                loss_components,
                opd,
            ) = out
            if self._branch_opd_on():
                opd_loss, opd_metrics = self._compute_opd_loss_branch(
                    input_ids, opd, model_inputs["last_hidden_states"], model_inputs["target_norm"]
                )
            else:
                opd_loss, opd_metrics = self._compute_opd_loss(input_ids, opd)
            loss = loss + float(getattr(self.args, "dflash_opd_weight", 1.0)) * opd_loss
            self._last_opd_metrics = opd_metrics
        else:
            (
                loss,
                accuracy,
                loss_per_position,
                acc_per_position,
                count_per_position,
                loss_components,
            ) = out
            self._last_opd_metrics = {}

        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            loss_components,
        )

    def _compute_opd_loss(self, input_ids: torch.Tensor, opd: dict):
        """Half on-policy OPD two-stream reverse-KL over the draft's proposal tree.

        Packs ALL sequences in the micro-batch into ONE multi-sequence tree and
        scores them in a SINGLE score_packed forward (cross-sequence isolation via
        the generalized tree mask). Student = the grad-carrying draft hidden at
        each proposed token's block slot; teacher = target hidden from the score
        engine (detached); both project through the shared frozen lm_head.

        The scored slots are then split per branch by greedy verify (draft-proposed
        token vs teacher argmax) into an accepted prefix (response stream) and a
        rejected suffix (rejected-draft stream, position-decayed), each scored with
        the k3 reverse-KL estimator (two KL terms: response + rejected-draft).

        Returns:
            (opd_loss, opd_metrics) — opd_metrics holds un-averaged sum/count
            scalars keyed by ``_OPD_METRIC_KEYS`` for DP-correct aggregation.
        """
        import ray

        from angelspec.models.ops.attention.tree import build_dflash_opd_batch_layout
        from angelspec.models.ops.loss.opd import (
            _OPD_METRIC_KEYS,
            opd_two_stream_kl_from_hs,
        )

        draft_hidden = opd["draft_hidden"]  # [B, n_blocks*bs, D] (grad)
        proposals = opd["proposals"].cpu()  # [B, n_blocks, bs] (detached ids)
        anchors = opd["anchor_positions"].cpu()
        keep = opd["block_keep_mask"].cpu()
        ids_cpu = input_ids.detach().cpu()
        bs = int(getattr(self.args, "dflash_block_size", 16))
        device = draft_hidden.device
        lm_head = self.target_lm_head_weight
        b = ids_cpu.shape[0]

        bl = build_dflash_opd_batch_layout(
            [ids_cpu[i] for i in range(b)],
            [proposals[i] for i in range(b)],
            [anchors[i] for i in range(b)],
            [keep[i] for i in range(b)],
            bs,
            max_anchors=getattr(self.args, "dflash_opd_max_anchors", None),
        )
        if bl.score_index.numel() == 0:
            z = draft_hidden.new_zeros(())
            return z, {k: z.detach().clone() for k in _OPD_METRIC_KEYS}

        # Round-robin across the data-parallel score engines; offset by dp_rank so
        # the training ranks don't all pile onto engine 0 first.
        rr = getattr(self, "_score_rr", self.dp_rank)
        self._score_rr = rr + 1
        engine = self.score_engine[rr % len(self.score_engine)]

        _score_t0 = time.perf_counter()
        teacher_bytes = ray.get(
            engine.score_packed.remote(
                bl.packed_ids.tolist(),
                bl.positions.tolist(),
                bl.doc_ids.tolist(),
                bl.anchor_of.tolist(),
                bl.score_index.tolist(),
                bl.trunk_doc_of.tolist(),
            )
        )
        self._log_opd_score_wait(time.perf_counter() - _score_t0)

        # score_packed returns a raw bf16 (M, H) blob (see score_worker_ext); rebuild
        # in-place instead of materializing a ~M*H nested Python list. bf16 already
        # matches draft_hidden.dtype, so this is numerically identical to the old path.
        H = int(draft_hidden.shape[-1])
        M = int(bl.score_index.numel())
        teacher = (
            torch.frombuffer(bytearray(teacher_bytes), dtype=torch.bfloat16)
            .view(M, H)
            .to(device=device, dtype=draft_hidden.dtype)
        )
        student = draft_hidden[bl.student_seq.to(device), bl.student_slot.to(device)]
        opd_loss, opd_metrics = opd_two_stream_kl_from_hs(
            student,
            teacher,
            bl.score_target_ids.to(device),
            lm_head,
            bs,
            response_stream_weight=float(
                getattr(self.args, "dflash_opd_response_stream_weight", 1.0)
            ),
            rejected_stream_weight=float(
                getattr(self.args, "dflash_opd_rejected_stream_weight", 1.0)
            ),
            position_decay=float(getattr(self.args, "dflash_opd_position_decay", 0.8)),
            position_decay_enabled=bool(
                getattr(self.args, "dflash_opd_position_decay_enabled", True)
            ),
            loss_max_clamp=getattr(self.args, "dflash_opd_loss_max_clamp", 10.0),
            logprob_min_clamp=getattr(self.args, "dflash_opd_logprob_min_clamp", -10.0),
        )
        return opd_loss, opd_metrics

    def _log_opd_score_wait(self, dt: float) -> None:
        """Accumulate score_packed RPC wall-time and log the running mean periodically
        (every 50 calls) so the OPD scoring overhead is visible without per-call spam."""
        self._opd_score_wait_s = getattr(self, "_opd_score_wait_s", 0.0) + dt
        self._opd_score_calls = getattr(self, "_opd_score_calls", 0) + 1
        if self._opd_score_calls % 50 == 0:
            logger.info(
                "OPD score_packed: %d calls, %.1f ms/call (%.1fs total)",
                self._opd_score_calls,
                1000.0 * self._opd_score_wait_s / self._opd_score_calls,
                self._opd_score_wait_s,
            )

    # Number of leading backward calls to probe; backward is where this model
    # peaks (FSDP unshards a whole MoE layer), so the first few carry the signal.
    _MEM_PROBE_CALLS = 3

    def _log_backward_memory(self, when: str) -> None:
        """Log allocator + driver memory around backward for the first few calls.

        Driver-free bytes matter independently of the allocator's own counters:
        the DSA sparse-MLA backward launches Triton kernels whose local memory is
        allocated by the driver, outside PyTorch's pool, and PyTorch does not
        return reserved memory on its own. That combination surfaces as
        "Triton Error [CUDA]: out of memory" at kernel launch rather than a
        torch.OutOfMemoryError, with no numbers attached — hence this probe.
        """
        n = getattr(self, "_mem_probe_calls", 0)
        if n >= self._MEM_PROBE_CALLS:
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        gib = float(1024**3)
        free, total = torch.cuda.mem_get_info()
        logger.info(
            "[mem] backward#%d %s: allocated=%.2f reserved=%.2f peak_alloc=%.2f "
            "peak_reserved=%.2f driver_free=%.2f/%.2f GiB",
            n,
            when,
            torch.cuda.memory_allocated() / gib,
            torch.cuda.memory_reserved() / gib,
            torch.cuda.max_memory_allocated() / gib,
            torch.cuda.max_memory_reserved() / gib,
            free / gib,
            total / gib,
        )

    def _backward(
        self,
        loss: torch.Tensor,
        accumulation_steps: int = 1,
        loss_scale: float | None = None,
    ) -> torch.Tensor:
        # Packing (A′): loss_scale is the row's token-weighted accumulation factor
        # (row_tokens / step_total_tokens), summing to 1 across the step's rows.
        # Non-packing: divide by the fixed accumulation_steps as before.
        if loss_scale is not None:
            scaled_loss = loss * loss_scale
        else:
            scaled_loss = loss / accumulation_steps
        self._log_backward_memory("pre")
        scaled_loss.backward()
        self._log_backward_memory("post")
        self._mem_probe_calls = getattr(self, "_mem_probe_calls", 0) + 1
        return loss

    # ------------------------------------------------------------------
    # Eval (no-grad forward on CPU-cached data) — mirrors Eagle3Trainer
    # ------------------------------------------------------------------

    def eval_forward(self, batch: dict) -> dict:
        """Single forward pass without backward — returns per-position tensors."""
        with torch.no_grad():
            _, _, loss_per_position, acc_per_position, count_per_position, loss_components = (
                self._forward(batch)
            )
        return {
            "loss_pp": loss_per_position.detach(),
            "acc_pp": acc_per_position.detach(),
            "count_pp": count_per_position.detach(),
            **loss_components,
        }

    def eval_from_cache(self) -> dict:
        """Run forward-only eval over all CPU-cached eval samples.

        Samples are stored individually (no padding). Re-collate into batches
        of ``eval_micro_batch_size`` (or ``micro_batch_size``) so the eval
        forward batch size is independent of cache generation throughput.
        """
        if not getattr(self, "_eval_cache", None):
            return {}

        eval_mbs = getattr(self.args, "eval_micro_batch_size", None) or self.args.micro_batch_size
        if self._eval_collator.usp_sequence_sharded and eval_mbs != 1:
            logger.warning(
                "Using eval_micro_batch_size=1 for sequence-sharded cached samples "
                "to preserve global shard offsets (requested %s)",
                eval_mbs,
            )
            eval_mbs = 1

        self.model.eval()
        all_metrics: list[dict] = []
        for i in range(0, len(self._eval_cache), eval_mbs):
            chunk = self._eval_cache[i : i + eval_mbs]
            batch = self._eval_collator(chunk)
            if not self._defer_batch_h2d():
                batch = {
                    k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
                }
            all_metrics.append(self.eval_forward(batch))

        self.model.train()

        return self._aggregate_eval_metrics(all_metrics)

    # ------------------------------------------------------------------
    # Subclass contract implementations
    # ------------------------------------------------------------------

    def _train_step(
        self,
        batch: dict,
        accumulation_steps: int,
        step: int,
        batch_idx: int,
        num_batches: int,
    ) -> dict:
        self._opd_last_verify = {}
        evt_fwd_s = torch.cuda.Event(enable_timing=True)
        evt_fwd_e = torch.cuda.Event(enable_timing=True)
        evt_bwd_s = torch.cuda.Event(enable_timing=True)
        evt_bwd_e = torch.cuda.Event(enable_timing=True)

        evt_fwd_s.record()
        (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            loss_components,
        ) = self._forward(batch)
        evt_fwd_e.record()

        evt_bwd_s.record()
        loss_scale = batch.get("_loss_scale") if isinstance(batch, dict) else None
        total_loss = self._backward(
            loss, accumulation_steps=accumulation_steps, loss_scale=loss_scale
        )
        evt_bwd_e.record()

        return {
            "loss": loss.detach(),
            "accuracy": accuracy.detach(),
            "loss_per_position": loss_per_position.detach(),
            "acc_per_position": acc_per_position.detach(),
            "count_per_position": count_per_position.detach(),
            "total_loss": total_loss.detach(),
            "_opd": getattr(self, "_last_opd_metrics", {}),
            "_opd_verify": dict(self._opd_last_verify),
            "_fwd_events": (evt_fwd_s, evt_fwd_e),
            "_bwd_events": (evt_bwd_s, evt_bwd_e),
            **loss_components,
        }

    @torch.no_grad()
    def _after_optimizer_step(self, step: int) -> None:
        """All-reduce MoE loads and apply the aux-loss-free expert-bias controller."""
        self._moe_aux_metrics = {}
        config = getattr(getattr(self, "draft_model", None), "config", None)
        if not getattr(config, "moe_aux_free_bias_update", False):
            return

        from angelspec.models.draft.mtp import Hy3MoE

        for name, module in self.draft_model.named_modules():
            if not isinstance(module, Hy3MoE) or not module.aux_free_bias_update:
                continue
            counts = module.take_expert_load_counts()
            if counts is None:
                continue
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            total = counts.sum()
            if total <= 0:
                continue
            fractions = counts / total
            ema = module.update_expert_load_ema(fractions)
            target = torch.full_like(ema, 1.0 / module.num_experts)
            direction = torch.sign(target - ema)
            # A common shift changes no top-k ordering. Centering avoids wasting
            # BF16 dynamic range on that null direction.
            direction.sub_(direction.mean())
            delta = direction * module.aux_free_bias_gamma
            self.optimizer.add_to_parameter(f"{name}.expert_bias", delta)

            layer = name.split(".")[1] if name.startswith("layers.") else name.replace(".", "_")
            prefix = f"train/moe_layer_{layer}"
            mean = fractions.mean().clamp_min(1e-12)
            entropy = -(
                fractions.clamp_min(1e-20) * fractions.clamp_min(1e-20).log()
            ).sum() / math.log(module.num_experts)
            self._moe_aux_metrics.update(
                {
                    f"{prefix}/used_experts": int((counts > 0).sum().item()),
                    f"{prefix}/max_share": fractions.max().item(),
                    f"{prefix}/load_cv": (fractions.std() / mean).item(),
                    f"{prefix}/entropy": entropy.item(),
                    f"{prefix}/ema_max_share": ema.max().item(),
                    f"{prefix}/bias_update_abs": delta.abs().mean().item(),
                }
            )

    def save_model(self, step: int, force_sync: bool = False) -> None:
        super().save_model(step, force_sync=force_sync)
        self._write_gate_sidecar(step)

    def _write_gate_sidecar(self, step: int) -> None:
        """Write raw logits + softmax weights + RMSNorm scales next to the checkpoint.

        No-op unless gated_sum. The read-out helpers gather sharded DTensors via
        collectives, so they run on all ranks; only rank 0 writes the JSON. Mirrors
        ``checkpoint.save``'s ``iter_{step+1:07d}`` directory.
        """
        if not self.args.checkpoint_dir:
            return
        dm = getattr(self, "draft_model", None)
        if dm is None or not hasattr(dm, "gate_weights"):
            return

        logits = dm.gate_logits()  # collectives on ALL ranks
        weights = dm.gate_weights()
        scales = dm.candidate_rmsnorm_scales()
        if dist.get_rank() != 0:
            return

        layer_ids = list(getattr(dm, "target_layer_ids", None) or range(weights.numel()))
        payload = {
            "step": step,
            "target_layer_ids": layer_ids,
            "raw_logits": logits.tolist(),
            "softmax_weights": weights.tolist(),
            "rmsnorm_scale": scales.tolist(),
            "effective_contribution": (weights * scales).tolist(),
        }
        ckpt_dir = Path(self.args.checkpoint_dir).expanduser() / f"iter_{step + 1:07d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out = ckpt_dir / "layer_gate_readout.json"
        with open(out, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Wrote layer_gate read-out to {out}")
