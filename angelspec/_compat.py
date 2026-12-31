"""Legacy module paths used by older scripts and pickled checkpoints."""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader

_MOVED = {
    f"angelspec.models.draft.{name}": f"angelspec.models.draft.adapters.{name}"
    for name in (
        "hy4_mla",
        "glm53_mla",
        "dsv41_mla",
        "dsv41_mhc",
        "dsv41_attentive_correction",
        "llama3_eagle",
        "deepseek_eagle",
    )
}
_MOVED.update(
    {
        "angelspec.models.dflash_loss": "angelspec.models.ops.loss.dflash_objective",
        "angelspec.models.dflash_head": "angelspec.models.heads.dflash",
        "angelspec.models.draft.serial_head": "angelspec.models.heads.serial",
        "angelspec.models.draft.path_selector": "angelspec.models.heads.path_selector",
        "angelspec.models.draft.attentive_correction": "angelspec.models.heads.attentive_correction",
        "angelspec.training.activation_checkpointing": "angelspec.training.fsdp",
        "angelspec.training.mtp_rope": "angelspec.training.position_config",
        "angelspec.training.muon_utils": "angelspec.training.optimizer",
        "angelspec.training.offline_mtp": "angelspec.training.offline",
        "angelspec.training.dfly_trainer": "angelspec.training.dflash_variants",
        "angelspec.training.dspark_trainer": "angelspec.training.dflash_variants",
    }
)
_MOVED.update(
    {
        f"angelspec.models.ops.{old}": f"angelspec.models.ops.{new}"
        for old, new in {
            "argmax": "memory_chunks",
            "loss_mask": "loss.mask",
            "dflash_loss": "loss.dflash",
            "dflash_chunked_loss": "loss.dflash",
            "dfly_opd_loss": "loss.opd",
            "attention_mask": "attention.masks",
            "dflash_mask": "attention.masks",
            "tree_layout": "attention.tree",
            "tree_mask": "attention.tree",
            "flex_attention": "attention.flex",
            "latent_attention": "attention.mla",
            "sparse_mla": "attention.mla",
            "sparse_indices": "attention.indices",
            "opd_indexer": "attention.indices",
            "dsa_kernels": "attention.dsa_kernels",
            "tilelang_dsa": "attention.tilelang_dsa",
            "tilelang_dsa_kernels": "attention.tilelang_dsa_kernels",
        }.items()
    }
)


def canonical_module_name(name: str) -> str:
    """Normalize legacy paths in string-based registries without importing them."""
    return _MOVED.get(name, name)


class _MovedModules(MetaPathFinder, Loader):
    """Resolve only missing legacy names, without eagerly loading trainers or MLA."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname in _MOVED:
            return spec_from_loader(fullname, self)
        return None

    def exec_module(self, module):
        # Return the canonical module itself so class identity and patches are shared.
        name = module.__name__
        sys.modules[name] = import_module(_MOVED[name])


# Ordinary Python imports take precedence. Only unresolved names reach this fallback.
sys.meta_path.append(_MovedModules())
