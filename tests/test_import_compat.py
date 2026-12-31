"""Old imports and checkpoint symbols must resolve to the current implementation."""

import pickle
from importlib import import_module
from importlib.util import find_spec

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "hy4_mla",
        "glm53_mla",
        "dsv41_mla",
        "dsv41_mhc",
        "dsv41_attentive_correction",
        "llama3_eagle",
        "deepseek_eagle",
    ],
)
def test_legacy_draft_imports_share_the_adapter_module(module):
    adapter = import_module(f"angelspec.models.draft.adapters.{module}")
    assert import_module(f"angelspec.models.draft.{module}") is adapter
    assert adapter.__spec__.name == f"angelspec.models.draft.adapters.{module}"


@pytest.mark.parametrize(
    ("previous", "current"),
    [
        ("dflash_loss", "ops.loss.dflash_objective"),
        ("dflash_head", "heads.dflash"),
        ("draft.serial_head", "heads.serial"),
        ("draft.path_selector", "heads.path_selector"),
        ("draft.attentive_correction", "heads.attentive_correction"),
    ],
)
def test_legacy_head_and_loss_modules(previous, current):
    legacy = import_module(f"angelspec.models.{previous}")
    assert legacy is import_module(f"angelspec.models.{current}")
    assert legacy.__spec__.name == f"angelspec.models.{current}"


@pytest.mark.parametrize(
    ("previous", "current", "symbol"),
    [
        ("draft.dflash", "heads.serial", "LogitCorrection"),
        ("draft.dfly", "heads.serial", "HiddenStatesCorrection"),
        ("draft.dspark", "heads.dspark", "VanillaMarkov"),
        ("draft.dspark", "heads.dspark", "AcceptRatePredictor"),
        ("draft.dspark", "heads.dspark", "DSparkHeadsMixin"),
        ("draft.path_selector", "ops.loss.dflash", "selector_training_candidates"),
        ("dflash_loss", "ops.loss.dflash_objective", "DFlashLossInputs"),
    ],
)
def test_legacy_head_and_loss_checkpoint_symbols(previous, current, symbol):
    reference = f"cangelspec.models.{previous}\n{symbol}\n.".encode()
    assert pickle.loads(reference) is getattr(import_module(f"angelspec.models.{current}"), symbol)


@pytest.mark.parametrize(
    ("previous", "current", "symbol"),
    [
        ("activation_checkpointing", "fsdp", "enable_dflash_activation_checkpointing"),
        ("mtp_rope", "position_config", "configure_mtp_rope"),
        ("muon_utils", "optimizer", "adjust_lr_for_muon"),
        ("muon_utils", "optimizer", "zeropower_via_newtonschulz5"),
        ("offline_mtp", "offline", "configure_offline_mtp"),
        ("offline_mtp", "offline", "initialize_offline_mtp"),
        ("dfly_trainer", "dflash_variants", "DFlyTrainer"),
        ("dspark_trainer", "dflash_variants", "DSparkTrainer"),
    ],
)
def test_legacy_training_symbols(previous, current, symbol):
    legacy = import_module(f"angelspec.training.{previous}")
    module = import_module(f"angelspec.training.{current}")
    assert legacy is module
    assert getattr(legacy, symbol) is getattr(module, symbol)


@pytest.mark.parametrize(
    ("previous", "current", "symbol"),
    [
        ("argmax", "memory_chunks", "chunked_argmax"),
        ("loss_mask", "loss.mask", "compute_assistant_loss_mask"),
        ("dflash_loss", "loss.dflash", "dflash_weight_mask"),
        ("dflash_chunked_loss", "loss.dflash", "chunked_dflash_loss"),
        ("dfly_opd_loss", "loss.opd", "opd_tempered_accept_loss_from_hs"),
        ("attention_mask", "attention.masks", "mtp_causal_mask"),
        ("dflash_mask", "attention.masks", "build_dflash_masks"),
        ("tree_layout", "attention.tree", "TreeLayout"),
        ("tree_mask", "attention.tree", "create_tree_mask_mod"),
        ("flex_attention", "attention.flex", "compile_friendly_flex_attention"),
        ("latent_attention", "attention.mla", "latent_attention"),
        ("sparse_mla", "attention.mla", "torch_sparse_mla"),
        ("sparse_indices", "attention.indices", "append_diagonal_kv_indices"),
        ("opd_indexer", "attention.indices", "fp8_coarse_logits"),
        ("dsa_kernels", "attention.dsa_kernels", "bind_dsa_kernel"),
        ("tilelang_dsa", "attention.tilelang_dsa", "tilelang_sparse_mla"),
    ],
)
def test_legacy_ops_imports(previous, current, symbol):
    legacy = import_module(f"angelspec.models.ops.{previous}")
    module = import_module(f"angelspec.models.ops.{current}")
    assert legacy is module
    assert getattr(legacy, symbol) is getattr(module, symbol)


def test_legacy_sparse_index_helpers():
    from angelspec.models.ops.attention import indices
    from angelspec.models.ops.sparse_mla import (
        finalize_sparse_indices,
        torch_lightning_indexer,
    )

    assert finalize_sparse_indices is indices.finalize_sparse_indices
    assert torch_lightning_indexer is indices.torch_lightning_indexer


def test_legacy_tilelang_kernel_path_resolves_without_loading_optional_backend():
    assert find_spec("angelspec.models.ops.tilelang_dsa_kernels") is not None
    assert find_spec("angelspec.models.ops.attention.tilelang_dsa_kernels") is not None


def test_loss_package_preserves_previous_entry_points():
    from angelspec.models.ops import loss
    from angelspec.models.ops.loss import distillation, mtp, opd

    assert loss.compiled_forward_kl_loss is distillation.compiled_forward_kl_loss
    assert loss.mtp_loss_from_hs is mtp.mtp_loss_from_hs
    assert loss.opd_two_stream_kl_from_hs is opd.opd_two_stream_kl_from_hs
    assert loss._OPD_METRIC_KEYS is opd._OPD_METRIC_KEYS


def test_pre_move_checkpoint_class_reference():
    # Protocol 0 GLOBAL reference, as stored before the module moved.
    cls = pickle.loads(b"cangelspec.models.draft.hy4_mla\nHy4DraftMLAAttention\n.")
    from angelspec.models.draft.adapters.hy4_mla import Hy4DraftMLAAttention

    assert cls is Hy4DraftMLAAttention


def test_unrelated_imports_still_fail():
    with pytest.raises(ModuleNotFoundError):
        import_module("angelspec.models.draft.not_an_adapter")


def test_only_moved_attention_builders_can_be_registered_by_their_old_path(monkeypatch):
    from angelspec.models.draft import attention_registry as registry

    monkeypatch.setattr(registry, "_BUILDERS", registry._BUILDERS.copy())
    registry.register_draft_attention("mla", "angelspec.models.draft.hy4_mla:build_hy4_self_attn")
    registry.register_draft_attention("custom", "angelspec.models.draft.adapters.custom:build")
    with pytest.raises(ValueError, match="already registered"):
        registry.register_draft_attention("custom", "angelspec.models.draft.custom:build")
