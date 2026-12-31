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

import json
import os
from pathlib import Path
from typing import Union

from transformers import AutoModelForCausalLM as AutoModelForCausalLMBase
from transformers import LlamaConfig, PretrainedConfig, modeling_utils
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from angelspec.models.draft.adapters.deepseek_eagle import Eagle3DeepseekV2ForCausalLM
from angelspec.models.draft.adapters.llama3_eagle import LlamaForCausalLMEagle3
from angelspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from angelspec.models.draft.dfly import DFlyConfig, DFlyDraftModel
from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
from angelspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
from angelspec.models.draft.mtp import MTPConfig, MTPDraftModel
from angelspec.utils.logging import logger


class AutoDraftModel(AutoModelForCausalLMBase):
    _model_mapping = {
        LlamaConfig: LlamaForCausalLMEagle3,
        DeepseekV3Config: Eagle3DeepseekV2ForCausalLM,
        DFlashConfig: DFlashDraftModel,
        DSparkConfig: DSparkDraftModel,
        DFly2Config: DFly2DraftModel,
        DFlyConfig: DFlyDraftModel,
        MTPConfig: MTPDraftModel,
    }

    @classmethod
    def resolve_model_class(cls, config: PretrainedConfig, *, family=None):
        """Resolve the same architecture for training and checkpoint conversion.

        Export uses the exact config class. Trainers can override it (e.g.
        DFly with a plain DFlashConfig). A variant sharing a trainer can
        declare that family while retaining its own registered architecture.
        """
        if family is None:
            family = type(config)
        elif getattr(type(config), "_trainer_family", None) is family:
            # A local config subclass may not have its own model registration yet.
            family = next(base for base in type(config).__mro__ if base in cls._model_mapping)
        model_cls = cls._model_mapping[family]
        if model_cls is not DFlashDraftModel:
            return model_cls

        # Both variants share DFlashConfig. Preserve gated_sum's precedence.
        if getattr(config, "fusion_type", None) == "gated_sum":
            from angelspec.models.draft.dflash_gated import DFlashGatedDraftModel

            return DFlashGatedDraftModel
        if getattr(config, "model_arch", "dflash") == "dflare":
            from angelspec.models.draft.dflare import DFlareDraftModel

            return DFlareDraftModel
        return model_cls

    @classmethod
    def from_config(cls, config: PretrainedConfig, torch_dtype=None, **config_kwargs):
        model_cls = cls.resolve_model_class(config)
        model = model_cls(config, **config_kwargs)

        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
            if hasattr(model, "restore_frozen_fp32"):
                model.restore_frozen_fp32()
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike[str]],
        *model_args,
        **kwargs,
    ):
        original_warn = modeling_utils.logger.warning

        def filtered_warning(msg):
            if "embed_tokens.weight" in str(msg) and "initialized" in str(msg):
                return
            original_warn(msg)

        modeling_utils.logger.warning = filtered_warning

        try:
            model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        finally:
            modeling_utils.logger.warning = original_warn

        return model


AutoEagle3DraftModel = AutoDraftModel


class AutoDraftModelConfig:
    _legacy_file_aliases = {
        "dflare_draft_config.json": "dflare_qwen3_8b_draft_config.json",
        "dflash_draft_config.json": "dflash_qwen3_8b_draft_config.json",
        "dspark_draft_config.json": "dspark_qwen3_8b_draft_config.json",
    }
    _config_mapping = {
        "LlamaForCausalLMEagle3": LlamaConfig,
        "Eagle3DeepseekV2ForCausalLM": DeepseekV3Config,
        "DFlashDraftModel": DFlashConfig,
        "DSparkDraftModel": DSparkConfig,
        "DFly2DraftModel": DFly2Config,
        "Qwen3DFlyModel": DFlyConfig,
        "DFlyDraftModel": DFlyConfig,
        "DFlareDraftModel": DFlashConfig,
        "DFlashGatedDraftModel": DFlashConfig,
        "MTPDraftModel": MTPConfig,
    }

    @classmethod
    def from_dict(cls, config: dict):
        config = dict(config)

        if "tie_word_embeddings" in config:
            logger.info("Set draft model tie_word_embeddings to False")
            config["tie_word_embeddings"] = False

        architectures = config.get("architectures", None)

        if architectures is None:
            raise ValueError("No architectures found in the config file")

        if len(architectures) != 1:
            raise ValueError("Only one architecture is supported")

        architecture = architectures[0]

        if architecture not in cls._config_mapping:
            raise ValueError(f"Architecture {architecture} not supported")
        if architecture == "DFlareDraftModel":
            if config.get("model_arch", "dflare") != "dflare":
                raise ValueError("DFlareDraftModel requires model_arch=dflare")
            config["model_arch"] = "dflare"
        if architecture == "DFlashGatedDraftModel":
            if config.get("fusion_type", "gated_sum") != "gated_sum":
                raise ValueError("DFlashGatedDraftModel requires fusion_type=gated_sum")
            config["fusion_type"] = "gated_sum"

        if "draft_vocab_size" not in config or config["draft_vocab_size"] is None:
            config["draft_vocab_size"] = config.get("vocab_size", None)

        return cls._config_mapping[architecture].from_dict(config)

    @classmethod
    def from_file(cls, config_path: str):
        if not os.path.exists(config_path):
            basename = os.path.basename(config_path)
            basename = cls._legacy_file_aliases.get(basename, basename)
            packaged = Path(__file__).resolve().parents[2] / "config" / basename
            if packaged.exists():
                config_path = str(packaged)
        with open(config_path, "r") as f:
            config = json.load(f)
        return cls.from_dict(config)
