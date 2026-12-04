# SPDX-License-Identifier: Apache-2.0
"""The DFly2 draft model: HY4's gated sparse MLA over the target's KV, Flash's latent
MoE, and DFly's MTP fusion and corrections, from an AngelSpec checkpoint.

One draft layer per paired target layer. A draft layer keeps no KV of its own beyond the
query block: ``HYV4DFlyTargetReuse`` aliases its cache onto the paired target layer's,
and the speculator writes the positions it may read into ``topk_indices`` -- the
selection the target's own indexer made for the row before the anchor, the local window
if the drafter reads one, then the block itself, causally. The layers declare
``dfly_external_topk``, so vLLM's HY4 sparse MLA runs no indexer of its own and reads
those key lists as they are.

The layer body mirrors ``angelspec.models.draft.dflash.DFlashDraftModel`` with
attention_type "mla" and draft_mlp_type "moe": pre-norm residual, gated MLA with a
learnable sink and a post-projection norm, then the Flash latent MoE. The block's anchor
slot adds ``mtp_fusion`` of the target's final hidden state at the anchor's predecessor,
and the speculator corrects the remaining slots one at a time (see ``speculator.py`` and
``correction.py``).
"""

import re
from collections.abc import Iterable
from copy import deepcopy
from types import SimpleNamespace

import torch
from hy4_dfly2.config import HY4DFly2SpeculatorConfig
from hy4_dfly2.correction import HY4DFly2HiddenCorrection
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.hy_v4.common.mrope import set_token_rope
from vllm.models.hy_v4.nvidia.attention import HYV4MLAAttention
from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyFusion
from vllm.models.hy_v4_flash.nvidia.moe import HYV4FlashMoE
from vllm.utils.math_utils import round_up

# Checkpoint projections vLLM keeps stacked, with the shard each one loads into.
_STACKED_PARAMS = (
    (".self_attn.q_a_proj.", ".self_attn.fused_qkv_a_proj.", 0),
    (".self_attn.kv_a_proj_with_mqa.", ".self_attn.fused_qkv_a_proj.", 1),
    (".shared_experts.gate_proj.", ".shared_experts.gate_up_proj.", 0),
    (".shared_experts.up_proj.", ".shared_experts.gate_up_proj.", 1),
    (".hidden_correction.gate_proj.", ".hidden_correction.gate_up_proj.", 0),
    (".hidden_correction.up_proj.", ".hidden_correction.gate_up_proj.", 1),
)
# Routed experts packed per layer: gate_up_proj [experts, 2 * intermediate, in] (gate
# rows first) and down_proj [experts, out, intermediate], both in nn.Linear's [out, in]
# layout.
_PACKED_EXPERTS = re.compile(r"(.+\.mlp\.experts)\.(gate_up_proj|down_proj)")
# Backend placeholders that no checkpoint carries; they keep their initialized unit
# scales.
_UNLOADED_LEAVES = (
    "q_scale",
    "k_scale",
    "v_scale",
    "q_zero_point",
    "k_zero_point",
    "v_zero_point",
)


def _attention_config(config, index_topk: int) -> SimpleNamespace:
    """What ``HYV4MLAAttention`` reads from its config. Every layer is sparse and is
    fed its key list from outside (``dfly_external_topk``), as HYV4's DFly layers are.
    """
    return SimpleNamespace(
        num_hidden_layers=config.num_hidden_layers,
        rms_norm_eps=config.rms_norm_eps,
        rope_parameters=dict(config.rope_parameters),
        gated_mla=config.gated_mla,
        gating_type=config.gating_type,
        learnable_sink=config.learnable_sink,
        attn_post_proj_norm=bool(config.attn_post_proj_norm),
        index_topk=index_topk,
        layer_types=["deepseek_sparse_attention"] * config.num_hidden_layers,
        indexer_types=["full"] * config.num_hidden_layers,
        dfly_external_topk=True,
    )


def _moe_config(config) -> SimpleNamespace:
    """What ``HYV4FlashMoE`` reads from its config (HYV4's names for AngelSpec's MoE
    fields).
    """
    latent = config.routed_expert_hidden_size
    return SimpleNamespace(
        hidden_size=config.hidden_size,
        hidden_act=config.hidden_act,
        rms_norm_eps=config.rms_norm_eps,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        expert_hidden_dim=config.moe_intermediate_size,
        num_shared_experts=config.num_shared_experts,
        route_norm=config.route_norm,
        router_scaling_factor=config.router_scaling_factor,
        swiglu_limit=config.swiglu_limit,
        routed_expert_hidden_size=latent if latent and latent != config.hidden_size else None,
        sandwich_norm=config.sandwich_norm,
    )


class HY4DFly2DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config,
        attention_config: SimpleNamespace,
        layer_idx: int,
        prefix: str,
        topk_indices: torch.Tensor,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.input_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HYV4MLAAttention(
            vllm_config=vllm_config,
            config=attention_config,
            hidden_size=hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=vllm_config.model_config.max_model_len,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices,
            layer_idx=layer_idx,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.mlp = HYV4FlashMoE(_moe_config(config), None, f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class HY4DFly2Model(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        # The draft config is this model's to adjust: the speculator points its own
        # ``model_config`` at it, so the sparse attention sees the key list width below.
        config = deepcopy(spec.draft_model_config.hf_config)
        self.config = config
        self.query_width = spec.num_speculative_tokens + 1
        # A query's key list, in HYV4 DFly's layout: the target's selection, the window,
        # the block.
        config.index_topk = round_up(
            config.target_index_topk + (config.context_local_window or 0) + self.query_width,
            128,
        )
        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, config.index_topk),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        attention_config = _attention_config(config, config.index_topk)
        # Bound to the target's embedding by the speculator after loading.
        self.embed_tokens = None
        self.layers = nn.ModuleList(
            HY4DFly2DecoderLayer(
                vllm_config,
                config,
                attention_config,
                index,
                f"{prefix}.layers.{index}",
                self.topk_indices[index],
            )
            for index in range(config.num_hidden_layers)
        )
        for layer in self.layers:
            attn = layer.self_attn
            if attn.learnable_sink and not attn.mla_attn.get_attn_backend().supports_sink():
                raise ValueError("DFly2 requires a draft backend that applies learnable sinks")
            # The eager sigmoid gate, as AngelSpec trains it.
            attn.use_hpc_gated_mla = False
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(config, f"{prefix}.mtp_fusion")
        self.hidden_correction = HY4DFly2HiddenCorrection(config, f"{prefix}.hidden_correction")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # Before the layers, as HYV4DFlyModel does: the M-RoPE rows every layer's
        # attention reads.
        set_token_rope(self.layers[0].self_attn.rotary_emb, positions, inputs_embeds)
        hidden_states, residual = inputs_embeds, None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class HY4DFly2ForCausalLM(nn.Module):
    speculator_config_class = HY4DFly2SpeculatorConfig
    has_own_lm_head = False
    has_own_embed_tokens = False
    draft_id_to_target_id = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.model = HY4DFly2Model(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        # Bound to the target's LM head by the speculator after loading.
        self.lm_head = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("DFly2 needs the target's LM head before computing logits")
        return self.logits_processor(self.lm_head, hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.layer_name for layer in self.model.layers]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_draft_weights(self, weights)


def load_draft_weights(model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    """Load an AngelSpec DFly2 checkpoint, whose tensor names are this module's own
    except for the projections vLLM keeps stacked and the routed experts it keeps
    packed per layer.
    """
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    for name, tensor in weights:
        packed = _PACKED_EXPERTS.fullmatch(name)
        if packed is not None:
            prefix, projection = packed.groups()
            down = projection == "down_proj"
            param_name = f"{prefix}.routed_experts.{'w2_weight' if down else 'w13_weight'}"
            param = params[param_name]
            shards = ("w2",) if down else ("w1", "w3")
            for expert, weight in enumerate(tensor):
                for shard, piece in zip(shards, weight.chunk(len(shards), dim=-2)):
                    param.weight_loader(
                        param,
                        piece,
                        param_name,
                        shard_id=shard,
                        expert_id=expert,
                        return_success=True,
                    )
            loaded.add(param_name)
            continue
        for old, new, shard in _STACKED_PARAMS:
            if old in name:
                param_name = name.replace(old, new)
                param = params[param_name]
                param.weight_loader(param, tensor, shard)
                loaded.add(param_name)
                break
        else:
            if name not in params:
                raise ValueError(f"unexpected DFly2 draft weight {name!r}")
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, tensor)
            loaded.add(name)
    missing = {
        name
        for name in params.keys() - loaded
        if not (".mla_attn." in name and name.rsplit(".", 1)[-1] in _UNLOADED_LEAVES)
    }
    if missing:
        raise ValueError(f"missing DFly2 draft weights: {sorted(missing)}")
    return loaded
