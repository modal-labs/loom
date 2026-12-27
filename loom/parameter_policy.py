"""Resolve per-weight numerical formats against a constructed model."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from .block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from .layers import Linear, LoRALinear
from .layers.expert_lora import ExpertLoRA
from .layers.host_embedding import MXFP8Embedding
from .numerics import DType, ParameterNumerics
from .optimizer.accumulation import full_fine_tuning
from .parallelism import Parallelism, expert_shards


def _parameter_policies(
    model: nn.Module,
    parallelism: Parallelism | None,
    *,
    wire_dtype: DType | None = None,
) -> tuple[dict[str, ParameterNumerics], dict[str, DType]]:
    from .fsdp import local_parameters
    from .models.moe import ExpertBank

    if getattr(model, "loom_replicas", False) and torch.distributed.is_initialized():
        replicas = torch.distributed.get_world_size()
        parallelism = parallelism or Parallelism(num_gpus=replicas)
        parallelism.validate_runtime(replicas)
    configured = getattr(model, "loom_parallelism", None)
    if configured is not None and parallelism is not None and parallelism != configured:
        raise ValueError("numerical policy layout differs from the model's FSDP mesh")
    parallelism = (
        parallelism or configured or getattr(model, "_fsdp_wire_layout", Parallelism())
    )

    full = full_fine_tuning(model)
    factors = {}
    local = local_parameters(model, parallelism) if parallelism.fsdp > 1 else set()
    sharded = (
        expert_shards(model) if hasattr(model, "expert_sharded_parameters") else set()
    )
    declared = getattr(model, "weight_operand_dtypes", {})
    weights = {}
    packed_owners = {}
    # Inspection reuses the paths selected before FSDP replaced the parameters.
    compressed: dict[str, DType] = (
        getattr(model, "_compressed_gradients", {}) if wire_dtype is None else {}
    )
    mxfp8_weights = set()
    for path, module in model.named_modules(remove_duplicate=False):
        prefix = f"{path}." if path else ""
        if isinstance(module, Linear) and module.mxfp8_training:
            mxfp8_weights.add(module.weight)
        elif isinstance(module, ExpertBank) and module.mxfp8_training:
            mxfp8_weights.update((module.gate_up_proj, module.down_proj))
        if isinstance(module, LoRALinear):
            for slot in range(module.num_adapters):
                group = "" if slot == 0 else f"extra_adapters.{slot - 1}."
                for factor in ("lora_A", "lora_B"):
                    name = f"{prefix}{group}{factor}.weight"
                    factors[name] = (name, module.weight.dtype)
        expert = getattr(module, "expert_lora", None)
        if isinstance(expert, ExpertLoRA):
            # Expert factors use the bank's activation dtype, even for packed weights.
            for slot in range(expert.num_adapters):
                group = "" if slot == 0 else f"extra_adapters.{slot - 1}."
                for factor, _ in expert.adapter_for_slot(slot).named_parameters(
                    recurse=False
                ):
                    projection, letter = factor.split("_")
                    name = f"{prefix}{group}{projection}_proj.lora_{letter}.weight"
                    key = f"{prefix}expert_lora.{group}{factor}"
                    factors[key] = (name, module.down_proj.dtype)
        if isinstance(module, (BlockScaledModule, MXFP8Embedding)):
            for param in module.parameters(recurse=False):
                packed_owners[param] = module

    for path, param in model.named_parameters(remove_duplicate=False):
        name, dtype = factors.get(path, (path, param.dtype))
        if name in weights:
            raise ValueError(f"duplicate canonical numerical policy name {name!r}")
        dtype = declared.get(name, dtype)
        shard = param.to_local() if isinstance(param, DTensor) else param
        owner = packed_owners.get(param)
        if isinstance(owner, MXFP8Embedding):
            # The physical scale tensor belongs to the same logical embedding.
            if param is owner.scale:
                continue
            storage = DType.MXFP8
            compute = backward = DType.BF16
        elif param in mxfp8_weights:
            storage = (
                shard.format
                if isinstance(shard, BlockScaledTensor)
                else DType.from_torch(param.dtype)
            )
            compute = backward = DType.MXFP8
        elif isinstance(shard, BlockScaledTensor):
            storage = shard.format
            compute = getattr(owner, "forward_dtype", storage)
            if storage == DType.FP8_BLOCK and isinstance(owner, (Linear, LoRALinear)):
                from .kernels.fp8_block import fp8_block_compute

                compute = fp8_block_compute(shard.device)
                backward = DType.BF16
            else:
                backward = getattr(owner, "backward_dtype", compute)
        else:
            storage = DType.from_torch(param.dtype)
            compute = backward = DType.from_torch(dtype)
        gradient = None
        if param.requires_grad:
            gradient = DType.FP32 if full else storage
        gathered = parallelism.fsdp > 1 and param not in local
        degree = (
            parallelism.fsdp if gathered else parallelism.ep if param in sharded else 1
        )
        replicas = parallelism.num_gpus // degree
        distributed = full and param.ndim > 0 and replicas > 1 and param.requires_grad
        # Native hybrid FSDP already reduced across replicas if the caller
        # applied a 2D mesh before building the optimizer.
        scatter = distributed and not (
            isinstance(param, DTensor) and param.device_mesh.ndim == 2
        )
        reduction = (
            DType.FP32 if (gathered or scatter) and gradient is not None else gradient
        )
        reduce_scatter = reduction if gathered or scatter else None
        eligible = reduce_scatter is not None and gradient in (DType.FP32, DType.BF16)
        if wire_dtype in (DType.BF16, DType.MXFP8) and eligible and param.ndim >= 2:
            compressed[path] = wire_dtype
        if path in compressed:
            if not eligible:
                raise ValueError(
                    f"{name}: {compressed[path].name} reduction requires a sharded FP32 or BF16 gradient"
                )
            reduce_scatter = compressed[path]
        weights[name] = ParameterNumerics(
            storage=storage,
            forward=compute,
            backward=backward,
            master=DType.FP32 if param.requires_grad else None,
            gradient=gradient,
            forward_all_gather=storage if gathered or distributed else None,
            gradient_reduce_scatter=reduce_scatter,
            gradient_all_reduce=reduction if replicas > 1 and not scatter else None,
        )
    missing = declared.keys() - weights.keys()
    if missing:
        raise ValueError(
            f"unknown provider weight operand names: {', '.join(sorted(missing))}"
        )
    return weights, compressed


def configure_parameter_numerics(
    model: nn.Module, *, parallelism: Parallelism | None = None
) -> dict[str, ParameterNumerics]:
    """Report the formats used by the model, optimizer and collectives."""
    policies, _ = _parameter_policies(model, parallelism)
    return policies


def compressed_gradients(model: nn.Module) -> dict[torch.Tensor, DType]:
    """Resolve paths after FSDP replaces the model's parameters."""
    return {
        model.get_parameter(path): dtype
        for path, dtype in getattr(model, "_compressed_gradients", {}).items()
    }


def configure_fsdp_transport(
    model: nn.Module,
    layout: Parallelism,
    *,
    reduce_scatter: str | None = None,
) -> dict[str, ParameterNumerics]:
    """Select gradient reduction for FSDP and ZeRO-1 before sharding."""
    formats = {"fp32": DType.FP32, "bf16_a2a": DType.BF16, "mxfp8_a2a": DType.MXFP8}
    if reduce_scatter is not None and reduce_scatter not in formats:
        raise ValueError(f"unsupported FSDP reduce-scatter strategy: {reduce_scatter}")
    if (
        reduce_scatter is not None
        and layout.fsdp == 1
        and (layout.num_gpus == 1 or not full_fine_tuning(model))
    ):
        raise ValueError(
            "gradient reduce-scatter requires fsdp > 1 or distributed full fine-tuning"
        )

    dtype = formats[reduce_scatter or "fp32"]
    policies, compressed = _parameter_policies(model, layout, wire_dtype=dtype)
    if dtype != DType.FP32 and not compressed:
        raise ValueError(
            f"no sharded matrix gradients eligible for {dtype.name} all-to-all"
        )
    if compressed != getattr(model, "_compressed_gradients", {}):
        if getattr(model, "loom_parallelism", None) is not None:
            raise ValueError("configure gradient reduction before sharding the model")
        setattr(model, "_compressed_gradients", compressed)
        if compressed:
            setattr(model, "_fsdp_wire_layout", layout)
        else:
            del model._fsdp_wire_layout
    return policies
