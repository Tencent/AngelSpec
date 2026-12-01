"""The released GLM-5.3-Flash DFly2 drafter: its config, mHC residuals over glm53_mla, and the
per-expert MoE layout its checkpoint stores."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from angelspec.models.dflash import DFlashModel
from angelspec.models.draft.auto import AutoDraftModel, AutoDraftModelConfig
from angelspec.models.draft.dflash import (
    DFlashConfig,
    DFlashDraftModel,
    fuse_moe_experts,
    split_moe_experts,
)
from angelspec.models.target.dsv41_target import (
    HC_PARAMS,
    check_hc_init_compatible,
    init_hc_from_target,
)
from angelspec.models.target.glm53_target import is_glm53_target
from tests.test_glm53_target import TOPK, H, _attention_input, _reuse

ROOT = Path(__file__).resolve().parents[1]
V = 101


def test_the_shipped_config_is_the_released_drafters():
    config = AutoDraftModelConfig.from_file(
        ROOT / "angelspec/config/dfly2_glm53_flash_draft_config.json"
    )
    assert config.attention_type == "glm53_mla"
    assert config.num_hidden_layers == 3
    assert config.target_kv_layers == config.target_index_layer == [35, 39, 43]
    assert config.target_layer_ids == [34, 38, 42]
    assert (
        config.draft_mlp_type,
        config.num_experts,
        config.num_experts_per_tok,
        config.num_shared_experts,
        config.moe_intermediate_size,
    ) == ("moe", 128, 3, 1, 2048)
    assert config.moe_router_use_sigmoid and config.moe_router_enable_expert_bias
    assert config.route_norm and config.router_scaling_factor == 2.5
    assert config.swiglu_limit == 10.0 and config.shared_expert_swiglu_clamp
    assert (config.hc_mult, config.hc_sinkhorn_iters, config.hc_eps) == (4, 20, 1e-6)
    assert config.enable_hidden_correction and config.attentive_correction
    assert config.attentive_correction_source_layer == -1
    assert config.attentive_correction_block_keys
    assert config.attentive_correction_block_mode == "gated"
    assert config.attentive_correction_block_kv_in == "hidden_embed"
    assert config.hidden_correction_intermediate_size == 4096
    assert config.mtp_fusion == "slot0"
    # From scratch: attention copied from the paired target layer, 128 of its routed experts.
    assert config.target_attn_init_layers == config.target_mlp_init_layers == [35, 39, 43]
    assert config.target_mlp_init_experts == "random" and config.moe_skip_expert_init
    assert config.target_hc_init_layers == [35, 39, 43]


# The released checkpoint's keys, {L} over its 3 layers and {e} over 128 experts.
RELEASE_KEYS = (
    "final_norm.weight",
    *(
        f"hidden_correction.{name}"
        for name in (
            "attention.block_gate.weight",
            "attention.block_gate_bias",
            "attention.block_rel_bias",
            "attention.block_sink",
            "attention.kv_a_layernorm.weight",
            "attention.kv_b_proj.weight",
            "attention.kv_in.weight",
            "attention.o_proj.weight",
            "attention.q_a_layernorm.weight",
            "attention.q_b_proj.weight",
            "attention.q_in.weight",
            "down_proj.weight",
            "embed_norm.weight",
            "gate_proj.weight",
            "hidden_norm.weight",
            "up_proj.weight",
        )
    ),
    *(f"layers.{{L}}.{name}" for name in HC_PARAMS),
    "layers.{L}.input_layernorm.weight",
    "layers.{L}.post_attention_layernorm.weight",
    "layers.{L}.mlp.experts.{e}.gate_proj.weight",
    "layers.{L}.mlp.experts.{e}.up_proj.weight",
    "layers.{L}.mlp.experts.{e}.down_proj.weight",
    "layers.{L}.mlp.gate.weight",
    "layers.{L}.mlp.gate.e_score_correction_bias",
    "layers.{L}.mlp.shared_experts.gate_proj.weight",
    "layers.{L}.mlp.shared_experts.up_proj.weight",
    "layers.{L}.mlp.shared_experts.down_proj.weight",
    *(
        f"layers.{{L}}.self_attn.{name}.weight"
        for name in (
            "kv_a_layernorm",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
            "q_a_layernorm",
            "q_a_proj",
            "q_b_proj",
        )
    ),
    "mtp_fusion.eh_proj.weight",
    "mtp_fusion.enorm.weight",
    "mtp_fusion.gate",
    "mtp_fusion.hnorm.weight",
)


def test_the_shipped_config_builds_the_released_keys():
    config = AutoDraftModelConfig.from_file(
        ROOT / "angelspec/config/dfly2_glm53_flash_draft_config.json"
    )
    with torch.device("meta"):
        keys = AutoDraftModel.from_config(config).state_dict()
    exported = {
        "model." + key
        for key in split_moe_experts(keys)
        if key != "embed_tokens.weight" and not key.startswith("confidence_head.")
    }
    released = {
        "model." + key.format(L=layer, e=expert)
        for key in RELEASE_KEYS
        for layer in range(3)
        for expert in range(128)
    }
    assert len(released) == 1233
    assert exported == released


def _draft_config(**kw):
    fields = dict(
        hidden_size=H,
        intermediate_size=128,
        num_hidden_layers=2,
        vocab_size=V,
        rms_norm_eps=1e-5,
        max_position_embeddings=1024,
        num_target_layers=2,
        target_hidden_size=H,
        target_num_hidden_layers=6,
        target_layer_ids=[0, 2],
        mask_token_id=100,
        attention_type="glm53_mla",
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=512,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=6,
        context_local_window=2,
        target_index_layer=[1, 3],
        target_index_topk=TOPK,
        target_kv_layers=[1, 3],
        dsa_backend="grouped",
        draft_mlp_type="moe",
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        hc_mult=4,
        target_hc_init_layers=[1, 3],
    )
    fields.update(kw)
    return DFlashConfig(**fields)


def test_mhc_still_needs_a_target_attention_that_has_it():
    with pytest.raises(ValueError, match="mHC residual"):
        _draft_config(attention_type="mla")


def test_mhc_over_glm53_mla_trains_through_the_wrapper():
    torch.manual_seed(0)
    draft = DFlashDraftModel(
        _draft_config(
            enable_hidden_correction=True,
            attentive_correction=True,
            attentive_correction_block_keys=True,
            attentive_correction_block_mode="gated",
        )
    ).float()
    draft.freeze_embedding()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        # As target_hc_init_layers leaves them: mixes that tell the copies apart.
        for layer in draft.layers:
            for name in HC_PARAMS:
                param = getattr(layer, name)
                param.copy_(torch.randn(param.shape, generator=g) * 0.3)
    wrapper = DFlashModel(draft_model=draft, block_size=4, num_anchors=3, causal_attn=True)
    reuse = _reuse()
    wrapper.attach_target_indexers(reuse.indexers())
    wrapper.attach_target_kv_latents(reuse.kv_modules())
    length = 40
    hidden = [_attention_input(reuse, layer, length, seed=layer).float() for layer in (1, 3)]
    loss = wrapper(
        input_ids=torch.randint(0, 100, (1, length), generator=g),
        hidden_states_list=hidden,
        loss_mask=torch.ones(1, length),
        lm_head_weight=torch.randn(V, H, generator=g),
        injected_anchors=torch.tensor([[6, 20, 31]]),
    )[0]
    loss.backward()
    assert torch.isfinite(loss)
    for layer in draft.layers:
        for name in HC_PARAMS:
            assert float(getattr(layer, name).grad.abs().sum()) > 0, name


def test_the_per_expert_layout_round_trips_through_the_fused_one():
    torch.manual_seed(0)
    draft = DFlashDraftModel(_draft_config())
    fused = {k: torch.randn_like(v) for k, v in draft.state_dict().items()}
    per_expert = split_moe_experts(fused)
    # The released checkpoint's names and nn.Linear [out, in] experts.
    mlp = "layers.1.mlp."
    assert per_expert[mlp + "experts.3.gate_proj.weight"].shape == (16, H)
    assert per_expert[mlp + "experts.3.down_proj.weight"].shape == (H, 16)
    for name in ("gate.weight", "gate.e_score_correction_bias", "shared_experts.up_proj.weight"):
        assert mlp + name in per_expert, name
    assert not [k for k in per_expert if "experts_" in k or "shared_mlp" in k]
    assert not [k for k in per_expert if "router" in k or "expert_bias" in k]
    assert len(per_expert) == len(fused) + 2 * 3 * (4 - 1)

    again = split_moe_experts(fuse_moe_experts(per_expert))
    assert again.keys() == per_expert.keys()
    for key, value in per_expert.items():
        assert torch.equal(again[key], value), key
    back = fuse_moe_experts(per_expert)
    assert back.keys() == fused.keys()
    for key, value in fused.items():
        assert torch.equal(back[key], value), key
    draft.load_state_dict(back, strict=True)

    # As the release stores them, under model.
    prefixed = fuse_moe_experts({"model." + k: v for k, v in per_expert.items()})
    assert prefixed.keys() == {"model." + k for k in fused}

    del per_expert[mlp + "experts.2.up_proj.weight"]
    with pytest.raises(ValueError, match="experts"):
        fuse_moe_experts(per_expert)


def _glm53_target_config(**kw):
    text = dict(
        model_type="glm5_next_text",
        hidden_size=H,
        num_hidden_layers=6,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
    )
    text.update(kw)
    return {"model_type": "glm5_next", "text_config": text}


def test_mhc_mixes_start_from_a_glm53_target(tmp_path):
    draft = DFlashDraftModel(_draft_config())
    g = torch.Generator().manual_seed(5)
    # GLM-5.3 checkpoints keep their layers under model.language_model.
    tensors = {
        f"model.language_model.layers.{layer}.{name}": torch.randn(
            getattr(draft.layers[0], name).shape, generator=g
        )
        for layer in range(6)
        for name in HC_PARAMS
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weight_map = {key: "model.safetensors" for key in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    config = _glm53_target_config()
    assert is_glm53_target(config)
    check_hc_init_compatible(config, draft.config, [1, 3])
    with pytest.raises(ValueError, match="hc_mult"):
        check_hc_init_compatible(_glm53_target_config(hc_mult=2), draft.config, [1, 3])

    init_hc_from_target(draft, str(tmp_path), [1, 3])
    for layer, source in zip(draft.layers, [1, 3]):
        for name in HC_PARAMS:
            want = tensors[f"model.language_model.layers.{source}.{name}"]
            assert torch.equal(getattr(layer, name), want), name


def test_a_warm_start_reads_the_released_layout(tmp_path):
    from angelspec.training.dflash_trainer import DFlashTrainer

    torch.manual_seed(0)
    source = DFlashDraftModel(_draft_config())
    expected = {k: v for k, v in source.state_dict().items() if k != "embed_tokens.weight"}
    released = {"model." + k: v.contiguous() for k, v in split_moe_experts(expected).items()}
    save_file(released, str(tmp_path / "model.safetensors"))

    torch.manual_seed(1)
    draft = DFlashDraftModel(_draft_config())
    trainer = object.__new__(DFlashTrainer)
    trainer.args = SimpleNamespace(draft_init_path=str(tmp_path))
    assert DFlashTrainer._load_draft_init_weights(trainer, draft) == []
    loaded = draft.state_dict()
    for key, value in expected.items():
        assert torch.equal(loaded[key], value), key
