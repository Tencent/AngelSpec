"""Hy4.1 flash BF16: training layout, target export, and optional checkpoint checks."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from angelspec.config.train_config import config_to_flat_args, load_config
from angelspec.models.draft.auto import AutoDraftModel, AutoDraftModelConfig
from angelspec.models.draft.dflash import DFlashRMSNorm, MTPFusion
from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
from angelspec.models.dspark import DSparkModel
from angelspec.models.target.target_kv_latent import TargetKVLatent
from tools.export_dfly_to_target import (
    INDEX,
    PREFIX,
    SHARD,
    dfly_fields,
    export,
    serving_key,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/vllm_hy_v4_1_flash_dfly21.yaml"
DRAFT = ROOT / "angelspec/config/dfly21_hy_v4_1_flash_draft_config.json"
TARGET = os.environ.get("HY41_FLASH_TARGET_MODEL")


def _served_shapes():
    with torch.device("meta"):
        model = AutoDraftModel.from_config(AutoDraftModelConfig.from_file(DRAFT))
    return {
        serving_key(k): tuple(v.shape)
        for k, v in model.state_dict().items()
        if k != "embed_tokens.weight"
    }


def test_recipe_and_export_widths(tmp_path, monkeypatch):
    monkeypatch.setenv("HY41_FLASH_TARGET_MODEL", str(tmp_path))
    monkeypatch.setenv("ANGELSPEC_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("HY41_FLASH_TRAIN_DATA", raising=False)
    args = config_to_flat_args(load_config(str(RECIPE)))
    assert ROOT / args.draft_model_config == DRAFT
    assert Path(args.train_data_path).is_file()
    assert args.store_last_hidden_states and args.last_hidden_states_prenorm
    assert args.dflash_block_size == 7 and args.dflash_causal_attn
    config = AutoDraftModelConfig.from_file(DRAFT)
    assert config.mtp_fusion == "fuse012" and config.mtp_fusion_init == "random"
    assert config.sample_from_anchor and not config.enable_hidden_correction
    assert config.confidence_head_with_lc and config.enable_logit_correction
    assert config.logit_correction_num_slots == args.dflash_block_size
    config.save_pretrained(tmp_path)
    fields = dfly_fields(json.loads((tmp_path / "config.json").read_text()))
    assert fields == dfly_fields(json.loads(DRAFT.read_text()))
    assert fields["dfly_block_size"] == 8 and fields["dfly_use_mtp_fuse012"]
    with pytest.raises(ValueError, match="--block-size 8"):
        dfly_fields(config.to_dict(), block_size=7)
    shapes = _served_shapes()
    assert len(shapes) == 91
    assert shapes[PREFIX + "confidence_head.proj.weight"] == (1, 3200)
    assert shapes[PREFIX + "logit_correction.slot_scale"] == (7,)
    assert shapes[PREFIX + "logit_correction.out_proj.weight"] == (120832, 128)
    for name in ("gate", "gate1", "gate2"):
        assert shapes[PREFIX + "mtp_fusion." + name] == (3072,)


def test_seven_slot_training_and_export(tmp_path):
    torch.manual_seed(42)
    rope = {"rope_theta": 10000.0, "rope_type": "default"}
    mla = dict(q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8)
    cfg = DFly2Config(
        model_arch="dflash",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_type="mla",
        v_head_dim=12,
        gated_mla=True,
        learnable_sink=True,
        rope_parameters=rope,
        target_kv_layers=[4],
        vocab_size=64,
        target_hidden_size=32,
        num_target_layers=2,
        target_num_hidden_layers=6,
        target_layer_ids=[1, 3],
        mask_token_id=63,
        mtp_fusion="fuse012",
        mtp_fusion_init="random",
        sample_from_anchor=True,
        enable_logit_correction=True,
        logit_correction_rank=8,
        logit_correction_num_slots=7,
        confidence_head_with_lc=True,
        **mla,
    )
    draft = DFly2DraftModel(cfg)
    draft.freeze_embedding()
    wrapper = DSparkModel(
        draft_model=draft, block_size=7, num_anchors=2, causal_attn=True, lk_loss_weight=1.0
    )
    target_config = dict(
        hidden_size=32, rms_norm_eps=1e-6, num_hidden_layers=6, rope_parameters=rope, **mla
    )
    wrapper.attach_target_kv_latents([TargetKVLatent(target_config, 4).float()])
    loss, *_, components = wrapper(
        input_ids=torch.randint(0, 63, (1, 24)),
        hidden_states_list=[torch.randn(1, 24, 32) for _ in range(2)],
        last_hidden_states=torch.randn(1, 24, 32),
        target_norm=DFlashRMSNorm(32),
        loss_mask=torch.ones(1, 24),
        lm_head_weight=torch.randn(64, 32),
        injected_anchors=torch.tensor([[3, 12]]),
        injected_keep_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    assert wrapper.first_pred_slot == 0 and "confidence_loss" in components
    loss.backward()
    fusion = draft.mtp_fusion
    for param in (fusion.gate, fusion.gate1, fusion.gate2, draft.logit_correction.out_proj.weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0

    target, src, out = (tmp_path / name for name in ("target", "draft", "served"))
    target.mkdir()
    (target / "config.json").write_text('{"dfly_block_size": 6}')
    (target / INDEX).write_text('{"weight_map": {}}')
    cfg.save_pretrained(src)
    state = draft.state_dict()
    save_file(state, src / "model.safetensors")
    export(str(target), str(src), str(out))
    assert json.loads((out / "config.json").read_text())["dfly_block_size"] == 8
    with safe_open(out / SHARD, framework="pt") as f:
        for name, value in state.items():
            if name != "embed_tokens.weight":
                assert torch.equal(f.get_tensor(serving_key(name)), value.bfloat16())
    del state["mtp_fusion.gate2"]
    save_file(state, src / "model.safetensors")
    with pytest.raises(ValueError, match="mtp_fusion.gate2"):
        export(str(target), str(src), str(tmp_path / "incomplete"))


def test_export_never_writes_through_existing_shard_links(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    weights = target / SHARD
    weights.write_bytes(b"original")
    served = tmp_path / "served"
    served.mkdir()
    (served / SHARD).symlink_to(weights)
    with pytest.raises(FileExistsError, match="empty export directory"):
        export(target, tmp_path / "draft", served)
    with pytest.raises(ValueError, match="outside the target"):
        export(target, tmp_path / "draft", target / "nested")
    assert weights.read_bytes() == b"original"


@pytest.mark.skipif(not TARGET, reason="set HY41_FLASH_TARGET_MODEL to a local BF16 checkpoint")
def test_released_image_layout_without_transformers_processor(tmp_path, monkeypatch):
    from PIL import Image

    from angelspec.data import dataset

    image = tmp_path / "grid.png"
    Image.new("RGB", (64, 64)).save(image)
    monkeypatch.setattr(dataset, "_worker_state", {})
    dataset._init_tokenize_worker(
        TARGET,
        False,
        "hy4-think",
        mm_processor_kwargs={"min_pixels": 4096, "max_pixels": 4194304},
        image_newline_as_placeholder=True,
    )
    dataset._worker_state["image_processor"] = None
    content = [{"type": "image", "image": str(image)}, {"type": "text", "text": "Color?"}]
    messages = [{"role": "user", "content": content}, {"role": "assistant", "content": "Black."}]
    row = dataset._tokenize_single((messages, 4096, False, {}))
    image_id = json.loads((Path(TARGET) / "config.json").read_text())["image_token_id"]
    assert len(row["image_newline_slots"]) == 2
    assert (torch.as_tensor(row["input_ids"]) == image_id).sum().item() == 6


@pytest.mark.skipif(not TARGET, reason="set HY41_FLASH_TARGET_MODEL to a local BF16 checkpoint")
def test_released_checkpoint():
    from angelspec.train_entry import (
        _get_draft_model_config,
        _validate_and_configure_dflash,
        _validate_and_configure_dspark,
    )

    target = Path(TARGET)
    args = config_to_flat_args(load_config(str(RECIPE), ["output_dir=.", "cache_dir=."]))
    draft = _get_draft_model_config(args)
    _validate_and_configure_dflash(args, draft)
    _validate_and_configure_dspark(args, draft)
    config = json.loads((target / "config.json").read_text())
    released = {k: v for k, v in config.items() if k.startswith("dfly_")}
    assert dfly_fields(draft.to_dict()) == released
    index = json.loads((target / INDEX).read_text())["weight_map"]
    keys = {k for k in index if k.startswith(PREFIX)}
    expected = _served_shapes()
    assert keys == expected.keys()
    for shard in {index[k] for k in keys}:
        with safe_open(target / shard, framework="pt") as f:
            for key in keys:
                if index[key] == shard:
                    assert tuple(f.get_slice(key).get_shape()) == expected[key]


@pytest.mark.skipif(
    not TARGET or not torch.cuda.is_available(), reason="needs BF16 target and CUDA"
)
def test_released_fusion_on_cuda():
    target = Path(TARGET)
    index = json.loads((target / INDEX).read_text())["weight_map"]
    prefix = PREFIX + "mtp_fusion."
    state = {}
    for key, shard in index.items():
        if key.startswith(prefix):
            with safe_open(target / shard, framework="pt") as f:
                state[key[len(prefix) :]] = f.get_tensor(key)
    fusion = MTPFusion(3072, "fuse012", rms_norm_eps=1e-5).cuda().bfloat16()
    fusion.load_state_dict(state, strict=True)
    x, h = torch.randn(2, 4, 3072, device="cuda", dtype=torch.bfloat16)
    delta = fusion(x, h, 7)
    projected = fusion.eh_proj(torch.cat([fusion.enorm(x), fusion.hnorm(h)], -1))
    for i, key in enumerate(("gate", "gate1", "gate2")):
        torch.testing.assert_close(delta[:, i], projected * state[key].cuda())
    assert torch.count_nonzero(delta[:, 3:]) == 0
    delta.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fusion.parameters())
