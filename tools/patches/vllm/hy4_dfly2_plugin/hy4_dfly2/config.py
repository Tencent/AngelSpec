# SPDX-License-Identifier: Apache-2.0
"""The drafter's checkpoint config and the speculative method that serves it.

Imported in every vLLM process, so CPU-only: nothing here may touch CUDA or import a
model.
"""

from hy4_dfly2 import DRAFT_ARCH, METHOD, MODEL_TYPE, TARGET_MODEL_TYPE
from transformers import PretrainedConfig
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig

# Keys a drafter may leave out: DFly2-B6 reads the target's selection alone, with no
# local window, and a published checkpoint carries no AngelSpec provenance.
_OPTIONAL_KEYS = {"context_local_window": None, "angelspec": None}

#: Block slots the correction's per-slot tables cover (AngelSpec MAX_BLOCK_SLOTS).
MAX_BLOCK_SLOTS = 16

# RoPE fields that must agree with the paired target layers'; a checkpoint may carry
# more (scaling parameters of a rope_type this drafter does not use), which the target
# ignores too.
_ROPE_FIELDS = ("rope_type", "rope_theta", "mrope_section", "mrope_interleaved")


class HY4DFly2DraftConfig(PretrainedConfig):
    """The config.json of an AngelSpec DFly2 drafter: the draft architecture, the target
    layers it reads, and the block it drafts. Every structural field is checked
    against the target by ``HY4DFly2SpeculatorConfig.adapt_draft_model_config``.
    """

    model_type = MODEL_TYPE

    def __init__(self, **kwargs) -> None:
        for name, default in _OPTIONAL_KEYS.items():
            kwargs.setdefault(name, default)
        super().__init__(**kwargs)


class HY4DFly2SpeculatorConfig(DFlySpeculatorConfig):
    """``method="hy4_dfly2"``: an AngelSpec DFly2 drafter from its own checkpoint.

    It runs as the built-in method "dfly", which is what gives it the target's KV
    aliases, index snapshots and query-block inputs, and what the HY4-Flash target
    recognizes. HYV4's own DFly config cannot serve it: that one derives the draft
    config from the target's and requires the draft weights inside the target
    checkpoint, with a dense FFN and no attentive correction.
    """

    speculator_class = "hy4_dfly2.speculator.HY4DFly2Speculator"

    @classmethod
    def default_model(cls, spec) -> str:
        raise ValueError(
            f"method '{METHOD}' needs speculative_config.model: the drafter's own checkpoint"
        )

    @classmethod
    def draft_hf_overrides(cls, spec):
        # Skip DFlySpeculatorConfig's, which refuses every target without a built-in
        # drafter.
        return super(DFlySpeculatorConfig, cls).draft_hf_overrides(spec)

    @classmethod
    def resolve_num_speculative_tokens(cls, spec) -> None:
        block = _block_size(spec.draft_model_config.hf_config)
        if spec.num_speculative_tokens is None:
            # The checkpoint block counts the anchor, which the target samples itself.
            spec.num_speculative_tokens = block - 1
        super().resolve_num_speculative_tokens(spec)
        if spec.num_speculative_tokens > block - 1:
            raise ValueError(
                f"this drafter was trained on a block of {block}, so it drafts at most "
                f"{block - 1} tokens, not {spec.num_speculative_tokens}"
            )
        if spec.num_speculative_tokens + 1 > MAX_BLOCK_SLOTS:
            raise ValueError(
                f"the correction's per-slot tables cover {MAX_BLOCK_SLOTS} block "
                f"slots, so it "
                f"drafts at most {MAX_BLOCK_SLOTS - 1} tokens"
            )

    @classmethod
    def adapt_draft_model_config(cls, spec) -> None:
        from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig

        draft, target = spec.draft_model_config, spec.target_model_config
        config, text = draft.hf_config, target.hf_text_config
        if draft.architectures[0] != DRAFT_ARCH:
            raise ValueError(
                f"method '{METHOD}' needs a {DRAFT_ARCH} drafter, got {draft.architectures}"
            )
        if text.model_type != TARGET_MODEL_TYPE:
            raise ValueError(
                f"method '{METHOD}' needs a {TARGET_MODEL_TYPE} target, got {text.model_type!r}"
            )
        if str(target.dtype) != "torch.bfloat16":
            raise ValueError(f"method '{METHOD}' needs a BF16 target dtype, got {target.dtype}")
        if draft.quantization is not None or spec.quantization is not None:
            raise ValueError(f"method '{METHOD}' drafters are BF16, not quantized")

        layers = _positive(config, "num_hidden_layers")
        _block_size(config)
        if getattr(config, "sample_from_anchor", False):
            raise ValueError(
                "DFly2 drafts the anchor as the target's bonus token: "
                "sample_from_anchor must be false"
            )
        if config.mtp_fusion != "slot0" or not config.enable_hidden_correction:
            raise ValueError("DFly2 needs mtp_fusion 'slot0' and the hidden correction")
        if config.draft_mlp_type != "moe":
            raise ValueError(
                f"this plugin builds the Flash latent MoE; draft_mlp_type is "
                f"{config.draft_mlp_type!r}"
            )
        if config.attentive_correction:
            if (
                not config.attentive_correction_block_keys
                or config.attentive_correction_block_mode != "gated"
                or config.attentive_correction_block_kv_in != "hidden_embed"
            ):
                raise ValueError(
                    "this plugin implements the gated attentive correction over "
                    "block keys projected from the full inputs (AngelSpec's default)"
                )
            if not isinstance(config.attentive_correction_source_layer, int):
                raise ValueError("attentive_correction_source_layer must be a draft layer index")
        if config.context_local_window is not None and (
            type(config.context_local_window) is not int or config.context_local_window < 0
        ):
            raise ValueError("context_local_window must be a nonnegative number of tokens")

        # The target layers this drafter reads: their RoPE must be the one it was
        # trained with, and both the KV and the index layers must be sparse (DSA) layers
        # of the target. The target's own DFly config checks all of that and returns
        # their shared RoPE.
        indices = config.target_index_layer
        if isinstance(indices, int) and not isinstance(indices, bool):
            indices = [indices] * layers
        config.target_index_layer = indices
        if indices is None:
            raise ValueError(
                "DFly2 reads the target's index selection: target_index_layer "
                "must name one sparse target layer per draft layer"
            )
        rope = HYV4FlashDFlySpeculatorConfig.target_rope_parameters(text, config)
        declared = dict(config.rope_parameters or {})
        for field in _ROPE_FIELDS:
            if declared.get(field) != rope.get(field):
                raise ValueError(
                    f"drafter and target disagree on rope {field}: "
                    f"{declared.get(field)!r} vs {rope.get(field)!r}"
                )
        if len(set(config.target_kv_layers)) != layers:
            raise ValueError("DFly2 needs a distinct target KV layer per draft layer")
        if config.target_index_topk != text.index_topk:
            raise ValueError(
                f"drafter target_index_topk {config.target_index_topk} disagrees with "
                f"the "
                f"target's index_topk {text.index_topk}"
            )
        if config.target_num_hidden_layers not in (None, text.num_hidden_layers):
            raise ValueError("drafter target_num_hidden_layers disagrees with the target")
        if config.target_hidden_size != target.get_hidden_size():
            raise ValueError("drafter target_hidden_size disagrees with the target")
        for field in ("vocab_size", "hidden_size", "kv_lora_rank", "qk_rope_head_dim"):
            if getattr(config, field) != getattr(text, field):
                raise ValueError(f"drafter and target disagree on {field}")

        parallel = spec.target_parallel_config
        for field in (
            "data_parallel_size",
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            if getattr(parallel, field) != 1:
                raise ValueError(f"method '{METHOD}' requires {field}=1")
        if spec.draft_tensor_parallel_size not in (None, parallel.tensor_parallel_size):
            raise ValueError("DFly2 draft and target must use the same TP size")
        tp = parallel.tensor_parallel_size
        # The draft runs TP-local, without expert parallelism: every TP-split dimension
        # of the drafter, attention heads and both MLP widths, has to divide by the
        # target's TP.
        for field in (
            "num_attention_heads",
            "moe_intermediate_size",
            "hidden_correction_intermediate_size",
        ):
            if _positive(config, field) % tp:
                raise ValueError(f"DFly2 {field} must be divisible by the target's TP size {tp}")
        super().adapt_draft_model_config(spec)


def _block_size(config) -> int:
    block = getattr(config, "block_size", None)
    if type(block) is not int or not 2 <= block <= 17:
        raise ValueError(f"DFly2 needs a block_size in [2, 17], got {block!r}")
    return block


def _positive(config, field: str) -> int:
    value = getattr(config, field, None)
    if type(value) is not int or value < 1:
        raise ValueError(f"DFly2 needs a positive {field}, got {value!r}")
    return value
