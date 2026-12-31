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

from contextlib import contextmanager
from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    checkpoint_wrapper,
)

from angelspec.utils.logging import logger


def _allreduce_with_divide_factor_hook(state: dict, bucket: dist.GradBucket):
    tensor = bucket.buffer()
    tensor.div_(state["divide_factor"])
    return (
        dist.all_reduce(tensor, group=state["process_group"], async_op=True)
        .get_future()
        .then(lambda fut: fut.value()[0])
    )


@contextmanager
def _init_on_device(device: torch.device, include_buffers: Optional[bool] = False):
    if include_buffers:
        with device:
            yield
        return

    old_register_parameter = nn.Module.register_parameter
    if include_buffers:
        old_register_buffer = nn.Module.register_buffer

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs["requires_grad"] = param.requires_grad
            module._parameters[name] = param_cls(module._parameters[name].to(device), **kwargs)

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            module._buffers[name] = module._buffers[name].to(device)

    if include_buffers:
        tensor_constructors_to_patch = {
            torch_function_name: getattr(torch, torch_function_name)
            for torch_function_name in ["empty", "zeros", "ones", "full"]
        }
    else:
        tensor_constructors_to_patch = {}

    def patch_tensor_constructor(fn):
        def wrapper(*args, **kwargs):
            kwargs["device"] = device
            return fn(*args, **kwargs)

        return wrapper

    try:
        nn.Module.register_parameter = register_empty_parameter
        if include_buffers:
            nn.Module.register_buffer = register_empty_buffer
        for torch_function_name in tensor_constructors_to_patch.keys():
            setattr(
                torch,
                torch_function_name,
                patch_tensor_constructor(getattr(torch, torch_function_name)),
            )
        yield
    finally:
        nn.Module.register_parameter = old_register_parameter
        if include_buffers:
            nn.Module.register_buffer = old_register_buffer
        for torch_function_name, old_torch_function in tensor_constructors_to_patch.items():
            setattr(torch, torch_function_name, old_torch_function)


@contextmanager
def init_empty_weights(include_buffers: bool = False):
    """Context manager that initialises models on the meta device (no memory).

    Args:
        include_buffers: Whether to also put all buffers on the meta device.
    """
    with _init_on_device(torch.device("meta"), include_buffers=include_buffers) as f:
        yield f


def fsdp2_load_full_state_dict(model, full_state, device_mesh, cpu_offload, ignored_params=()):
    """Load a full state dict into an FSDP2 model, broadcasting from rank 0.

    Args:
        model: FSDP2-wrapped model.
        full_state: State dict (only rank 0 has real weights, others have empty dict).
        device_mesh: Device mesh for FSDP.
        cpu_offload: If not None, enables StateDictOptions cpu_offload.
        ignored_params: Parameters passed as ``apply_fsdp2(ignored_params=...)``;
            they are plain replicated tensors, broadcast like buffers.
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
    )

    if dist.get_rank() == 0:
        model = model.to(device=torch.cuda.current_device(), non_blocking=True)
    else:
        model = model.to_empty(device=torch.cuda.current_device())
    # fully_shard's to_empty leaves ignored params on meta; broadcasting a meta
    # tensor enqueues nothing, which desyncs every later collective. Swapped in
    # place because callers hold these parameter objects.
    for param in ignored_params:
        if param.is_meta:
            empty = torch.empty_like(param, device=torch.cuda.current_device())
            torch.utils.swap_tensors(param, nn.Parameter(empty, requires_grad=param.requires_grad))

    is_cpu_offload = cpu_offload is not None
    options = StateDictOptions(
        full_state_dict=True, cpu_offload=is_cpu_offload, broadcast_from_rank0=True
    )

    set_model_state_dict(model, full_state, options=options)

    for _name, buf in model.named_buffers():
        dist.broadcast(buf, src=0)
    for param in ignored_params:
        dist.broadcast(param.data, src=0)

    if is_cpu_offload:
        model.to("cpu", non_blocking=True)
        for buf in model.buffers():
            buf.data = buf.data.to(torch.cuda.current_device())
        for param in ignored_params:
            param.data = param.data.to(torch.cuda.current_device())

    return model


def enable_dflash_activation_checkpointing(draft_model):
    for index, layer in enumerate(draft_model.layers):
        kernel = getattr(getattr(layer, "self_attn", None), "dsa_kernel", None)
        if kernel is not None and not kernel.recompute_safe:
            raise ValueError(
                f"dsa_backend={kernel.name!r} with these options does not reproduce its forward "
                "on recompute, so it cannot run under activation checkpointing"
            )
        if not isinstance(layer, CheckpointWrapper):
            draft_model.layers[index] = checkpoint_wrapper(
                layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            )


def fused_expert_shard_units(model: nn.Module) -> List[nn.Module]:
    from angelspec.models.draft.mtp import FusedExpertProj

    return [module for module in model.modules() if isinstance(module, FusedExpertProj)]


def mtp_linear_shard_units(model: nn.Module) -> List[nn.Module]:
    """MTP Linear layers that get their own FSDP unit.

    ``kv_b_proj`` stays in the root unit: the absorbed MLA path (sparse DSA) reads
    its weight without calling its forward, and FSDP2 only unshards a unit, and
    reduces its gradient, around that unit's forward. The fp32 router gate also
    stays in the root unit.
    """
    return [
        module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and ("midlayer" in name or "eh_proj" in name)
        and "lm_head" not in name
        and "router.gate" not in name
        and not name.endswith("kv_b_proj")
    ]


def apply_fsdp2(
    model,
    mesh=None,
    cpu_offload=False,
    args=None,
    modules_to_shard: Optional[List[nn.Module]] = None,
    ignored_params: Optional[set] = None,
):
    """Apply FSDP v2 or DDP to a model.

    Args:
        model: The model to wrap with FSDP/DDP.
        mesh: Optional DeviceMesh for FSDP. If None, uses all ranks.
        cpu_offload: If True, offload parameters, gradients, and optimizer states to CPU.
        args: Arguments containing precision settings (fp16/bf16) and fsdp_strategy.
        modules_to_shard: Explicit list of sub-modules to individually shard
            before sharding the root model.  When *None* the root model is
            sharded as a single unit.
        ignored_params: FULL_SHARD only. Grad-free parameters FSDP must neither
            shard nor cast to the bf16 compute dtype (they stay replicated in their
            own dtype). Their gradients are never reduced, so they must not get any.
    """
    from torch.distributed._composable.replicate import replicate
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        MixedPrecisionPolicy,
        fully_shard,
    )

    strategy = getattr(args, "fsdp_strategy", "REPLICATE") if args else "REPLICATE"
    strategy = strategy.upper()

    if strategy == "REPLICATE":
        logger.info("Using REPLICATE strategy (DDP-like, gradient all-reduce only)")
        # Splitting compiled graphs at DDP buckets breaks AOTAutograd's partitioner on
        # activation-checkpointed regions.
        torch._dynamo.config.optimize_ddp = False
        replicate(model, device_mesh=mesh)
        if args is not None and getattr(args, "attention_backend", None) == "usp":
            sp_size = getattr(args, "sp_ulysses_size", 1) * getattr(args, "sp_ring_size", 1)
            if sp_size > 1:
                process_group = mesh.get_group() if mesh is not None else dist.group.WORLD
                divide_factor = dist.get_world_size(process_group) // sp_size
                if divide_factor <= 0:
                    raise ValueError(
                        f"Invalid USP grad divide factor: world_size="
                        f"{dist.get_world_size(process_group)}, sp_size={sp_size}"
                    )
                model.register_comm_hook(
                    {
                        "process_group": process_group,
                        "divide_factor": divide_factor,
                    },
                    _allreduce_with_divide_factor_hook,
                )
                logger.info(
                    f"Registered USP replicate grad hook (all_reduce / {divide_factor}, sp_size={sp_size})"
                )
        return model
    elif strategy != "FULL_SHARD":
        raise ValueError(f"Unknown fsdp_strategy: {strategy}. Use 'FULL_SHARD' or 'REPLICATE'")

    logger.info("Using FULL_SHARD strategy (FSDP, sharded parameters)")

    offload_policy = CPUOffloadPolicy() if cpu_offload else None

    param_dtype = torch.bfloat16
    reduce_dtype_str = getattr(args, "fsdp_reduce_dtype", "float32") if args else "float32"
    reduce_dtype = torch.bfloat16 if reduce_dtype_str == "bfloat16" else torch.float32

    if args is not None and getattr(args, "fp16", False):
        param_dtype = torch.float16

    logger.info(
        f"FSDP MixedPrecision Policy: param_dtype={param_dtype}, reduce_dtype={reduce_dtype}"
    )

    fsdp_kwargs = {
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
        ),
        "offload_policy": offload_policy,
        "mesh": mesh,
    }

    if ignored_params:
        fsdp_kwargs["ignored_params"] = set(ignored_params)
        modules_to_shard = [
            module
            for module in modules_to_shard or []
            if any(p not in ignored_params for p in module.parameters())
        ]

    for module in modules_to_shard or []:
        fully_shard(module, **fsdp_kwargs)

    fully_shard(model, **fsdp_kwargs)
    logger.info(f"FSDP units: {len(modules_to_shard or []) + 1} (including the root)")

    if args is not None and not getattr(args, "fsdp_backward_prefetch", True):
        units = [*(modules_to_shard or []), model]
        for unit in units:
            if not hasattr(unit, "set_modules_to_backward_prefetch"):
                raise RuntimeError(
                    "fsdp_backward_prefetch=false requires "
                    "FSDPModule.set_modules_to_backward_prefetch"
                )
            unit.set_modules_to_backward_prefetch([unit])
        logger.info("FSDP backward prefetch disabled for %d unit(s)", len(units))

    return model
