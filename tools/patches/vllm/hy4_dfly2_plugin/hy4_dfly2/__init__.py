# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin serving the AngelSpec DFly2 drafter of Hy4-flash (vllm-project/vllm).

vLLM loads `register` in every process through the ``vllm.general_plugins`` entry point
declared by the ``hy4_dfly2-0.1.0.dist-info`` directory next to this package, so putting
this directory on PYTHONPATH is the whole installation. Everything registered here
must stay cheap to import: the API server and the engine core load it too, and must not
touch CUDA.

The drafter runs on vLLM's built-in DFly machinery (the target's KV aliases, its index
snapshots and the fused query-block inputs), which HY4-Flash already supports, under a
speculative method of its own, because its weights live in their own checkpoint instead
of the target's.
"""

#: ``model_type`` of the drafter's config.json.
MODEL_TYPE = "hy4_angelspec_draft"
#: ``architectures[0]`` of the drafter's config.json.
DRAFT_ARCH = "HY4DFlyDraftModel"
#: ``--speculative-config`` method that serves it.
METHOD = "hy4_dfly2"
#: The only target this drafter is trained for.
TARGET_MODEL_TYPE = "hy_v4_flash"

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True

    from hy4_dfly2.config import HY4DFly2DraftConfig
    from vllm import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    _CONFIG_REGISTRY[MODEL_TYPE] = HY4DFly2DraftConfig
    # Lazily, so that no process that merely inspects the architecture imports CUDA.
    ModelRegistry.register_model(DRAFT_ARCH, "hy4_dfly2.model:HY4DFly2ForCausalLM")
    register_speculative_method(METHOD, "hy4_dfly2.config.HY4DFly2SpeculatorConfig")
