"""``qwen4_moe`` HuggingFace config aliases.

Qwen4 checkpoints declare ``model_type="qwen4_moe"`` (wrapper) and
``model_type="qwen4_moe_text"`` (text config), which transformers does not know;
it ships the same architecture under its experimental name ``qwen4_exp``. Without
a registered class, ``AutoConfig.from_pretrained`` raises before AngelSpec can read
the target's metadata: the trainer needs the vocab size and hidden size to build
the teacher head, and the sglang engine needs the hidden size for its transfer
shapes.

These aliases map the checkpoint's names onto transformers' own ``qwen4_exp``
classes, so no second copy of the schema has to be kept in step with the
checkpoint. sglang's ``Qwen4MoeConfig`` does the same thing for its own readers;
whichever registers first wins, and both resolve to a config with a ``text_config``.

The target-reuse modules do not go through here: they read the raw ``config.json``
(``target_indexer.load_target_config``), where the layer types are still spelled
``full_attention``. transformers' text config rewrites those to
``indexed_attention``, which is why this must not be fed to them.

Registered into ``transformers.AutoConfig`` by
``angelspec.utils.hf_config_registry.register_extra_hf_configs``.
"""

import copy

from transformers.models.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)


def _normalize_qwen4_config_dict(config_dict: dict) -> dict:
    """Rewrite the checkpoint's ``qwen4*`` model types to transformers' ``qwen4_exp*``."""
    normalized = copy.deepcopy(config_dict)
    normalized["model_type"] = Qwen4ExpConfig.model_type
    text_config = normalized.get("text_config")
    if isinstance(text_config, dict):
        text_config["model_type"] = Qwen4ExpTextConfig.model_type
    vision_config = normalized.get("vision_config")
    if isinstance(vision_config, dict):
        vision_config["model_type"] = Qwen4ExpVisionConfig.model_type
    return normalized


class _Qwen4ConfigAlias(Qwen4ExpConfig):
    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpConfig.from_dict(
            _normalize_qwen4_config_dict({**config_dict, "model_type": cls.model_type}),
            **kwargs,
        )


class Qwen4MoeConfig(_Qwen4ConfigAlias):
    model_type = "qwen4_moe"


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"
