"""Resolve per-weight numerical formats against a constructed model."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from .block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from .layers import Linear, LoRALinear
from .layers.expert_lora import ExpertLoRA
from .layers.host_embedding import MXFP8Embedding
from .layers.linear import _LinearFactors
from .numerics import DType, ParameterNumerics
from .optimizer.accumulation import full_fine_tuning
from .parallelism import Parallelism, expert_shards


@dataclass
class _Weight:
    path: str
    tensor: torch.Tensor
    policy: ParameterNumerics
    layer: Linear | LoRALinear | _LinearFactors | None = None
    operand: str | None = None


def _model_weights(model: nn.Module, parallelism: Parallelism) -> dict[str, _Weight]:
    from .fsdp import local_parameters

    full = full_fine_tuning(model)
    operands = {}
    local = local_parameters(model, parallelism) if parallelism.fsdp > 1 else set()
    sharded = (
        expert_shards(model) if hasattr(model, "expert_sharded_parameters") else set()
    )
    declared = getattr(model, "weight_operand_dtypes", {})
    weights = {}
    packed_owners = {}
    compressed = getattr(model, "_mxfp8_gradients", ())
    mxfp8_weights = set()
    for path, module in model.named_modules(remove_duplicate=False):
        prefix = f"{path}." if path else ""
        if getattr(module, "training_grad_key", None) is not None:
            if isinstance(module, nn.Linear):
                mxfp8_weights.add(module.weight)
            else:
                mxfp8_weights.update((module.gate_up_proj, module.down_proj))
        if isinstance(module, (Linear, LoRALinear)) and module.bias is None:
            name = f"{prefix}weight"
            operands[name] = (name, module, "weight", module.weight.dtype)
        if isinstance(module, LoRALinear):
            for slot in range(module.num_adapters):
                factors = module.adapter_for_slot(slot)
                group = "" if slot == 0 else f"extra_adapters.{slot - 1}."
                for factor in ("lora_A", "lora_B"):
                    name = f"{prefix}{group}{factor}.weight"
                    operands[name] = (name, factors, factor, module.weight.dtype)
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
                    operands[key] = (name, None, None, module.down_weight.dtype)
        if isinstance(module, (BlockScaledModule, MXFP8Embedding)):
            for param in module.parameters(recurse=False):
                packed_owners[param] = module

    for path, param in model.named_parameters(remove_duplicate=False):
        name, layer, operand, dtype = operands.get(
            path, (path, None, None, param.dtype)
        )
        if name in weights:
            raise ValueError(f"duplicate canonical numerical policy name {name!r}")
        dtype = declared.get(name, dtype)
        if layer is not None:
            dtype = layer.compute_dtypes.get(operand, dtype)
        shard = param.to_local() if isinstance(param, DTensor) else param
        owner = packed_owners.get(param)
        if isinstance(owner, MXFP8Embedding):
            # The physical scale tensor belongs to the same logical embedding.
            if param is owner.scale:
                continue
            storage = DType.MXFP8
            compute = backward = DType.BF16
        elif param in mxfp8_weights:
            layer = operand = None
            storage = DType.from_torch(param.dtype)
            compute = backward = DType.MXFP8
        elif isinstance(shard, BlockScaledTensor):
            layer = operand = None
            storage = shard.format
            compute = getattr(owner, "forward_dtype", storage)
            if storage == DType.FP8_BLOCK and isinstance(owner, (Linear, LoRALinear)):
                from .kernels.fp8_block import fp8_block_compute

                compute = fp8_block_compute(shard.device)
            backward = getattr(owner, "backward_dtype", compute)
        else:
            storage = DType.from_torch(param.dtype)
            compute = backward = DType.from_torch(dtype)
        gradient = storage if param.requires_grad else None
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
        if path in compressed:
            if reduce_scatter is None or gradient not in (DType.FP32, DType.BF16):
                raise ValueError(
                    f"{name}: MXFP8 reduction requires a sharded FP32 or BF16 gradient"
                )
            reduce_scatter = DType.MXFP8
        weights[name] = _Weight(
            path,
            param,
            ParameterNumerics(
                storage=storage,
                forward=compute,
                backward=backward,
                master=DType.FP32 if param.requires_grad else None,
                gradient=gradient,
                forward_all_gather=storage if gathered or distributed else None,
                gradient_reduce_scatter=reduce_scatter,
                gradient_all_reduce=reduction if replicas > 1 and not scatter else None,
            ),
            layer,
            operand,
        )
    missing = declared.keys() - weights.keys()
    if missing:
        raise ValueError(
            f"unknown provider weight operand names: {', '.join(sorted(missing))}"
        )
    return weights


def mxfp8_gradients(model: nn.Module) -> set[torch.Tensor]:
    """Resolve paths after FSDP replaces the model's parameters."""
    return {
        model.get_parameter(path) for path in getattr(model, "_mxfp8_gradients", ())
    }


def configure_fsdp_transport(
    model: nn.Module,
    layout: Parallelism,
    *,
    reduce_scatter: str | None = None,
) -> dict[str, ParameterNumerics]:
    """Select gradient reduction for FSDP and ZeRO-1 before sharding."""
    if reduce_scatter not in (None, "fp32", "mxfp8_a2a"):
        raise ValueError(f"unsupported FSDP reduce-scatter strategy: {reduce_scatter}")
    if (
        reduce_scatter is not None
        and layout.fsdp == 1
        and (layout.num_gpus == 1 or not full_fine_tuning(model))
    ):
        raise ValueError(
            "gradient reduce-scatter requires fsdp > 1 or distributed full fine-tuning"
        )

    compress = reduce_scatter == "mxfp8_a2a"
    if not compress and not getattr(model, "_mxfp8_gradients", None):
        return configure_parameter_numerics(model, parallelism=layout)
    rules = {
        name: {"gradient_reduce_scatter": DType.MXFP8 if compress else DType.FP32}
        for name, weight in _model_weights(model, layout).items()
        if weight.tensor.ndim >= 2
        and weight.policy.gradient in (DType.FP32, DType.BF16)
        and weight.policy.gradient_reduce_scatter is not None
    }
    if compress and not rules:
        raise ValueError("no sharded matrix gradients eligible for MXFP8 all-to-all")
    return configure_parameter_numerics(model, rules, parallelism=layout)


def _merged(
    policy: ParameterNumerics, rule: ParameterNumerics | Mapping[str, str | None]
) -> ParameterNumerics:
    if isinstance(rule, ParameterNumerics):
        return rule
    if not isinstance(rule, Mapping):
        raise ValueError(
            "expected a ParameterNumerics or a mapping of numerical fields"
        )
    fields = dict(rule)
    if "forward" in fields:
        fields.setdefault("backward", fields["forward"])
    return ParameterNumerics.from_dict({**policy.to_dict(), **fields})


def configure_parameter_numerics(
    model: nn.Module,
    overrides: Mapping[str, ParameterNumerics | Mapping[str, str | None]] | None = None,
    *,
    parallelism: Parallelism | None = None,
) -> dict[str, ParameterNumerics]:
    """Inspect effective per-weight policies and apply supported operand overrides.

    Keys select canonical weight names, either exactly or by case-sensitive shell
    glob. Each name may match one rule. A rule on a tied alias applies to all
    uses, and separate rules on tied aliases must resolve to the same policy.
    Partial mappings inherit existing settings. Setting just forward also sets
    backward. The complete request is validated before any layer is changed.
    Providers can declare fixed arithmetic through a `weight_operand_dtypes`
    mapping from canonical parameter names to torch dtypes.
    """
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
    parallelism.validate_runtime()
    weights = _model_weights(model, parallelism)
    result = {name: weight.policy for name, weight in weights.items()}
    if overrides is None:
        return result
    if not isinstance(overrides, Mapping) or any(
        type(k) is not str or not k for k in overrides
    ):
        raise ValueError(
            "numerical overrides require a mapping with nonempty string selectors"
        )

    # Multiple canonical names may point to the same physical leaf. Preserve
    # names for checkpoint consumers and validate overrides on every use.
    selectors = {}
    tied_rules = defaultdict(set)
    for selector in sorted(overrides):
        matches = (
            [selector]
            if selector in weights
            else [n for n in weights if fnmatchcase(n, selector)]
        )
        if not matches:
            raise ValueError(f"numerical selector {selector!r} matched no weights")
        for name in matches:
            if name in selectors:
                raise ValueError(
                    f"overlapping numerical selectors {selectors[name]!r} and {selector!r} for {name!r}"
                )
            selectors[name] = selector
            tied_rules[id(weights[name].tensor)].add(selector)

    updates = []
    compressed: set[str] = set(getattr(model, "_mxfp8_gradients", ()))
    for name, weight in weights.items():
        rules = tied_rules.get(id(weight.tensor))
        if not rules:
            continue
        try:
            candidates = {_merged(weight.policy, overrides[s]) for s in sorted(rules)}
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}: {error}") from error
        if len(candidates) != 1:
            raise ValueError(f"conflicting numerical rules on tied weight {name!r}")
        requested = candidates.pop()
        supported = {"forward", "backward"} if weight.layer is not None else set()
        if (
            weight.policy.gradient_reduce_scatter is not None
            and weight.policy.gradient in (DType.FP32, DType.BF16)
            and requested.gradient_reduce_scatter in (DType.FP32, DType.MXFP8)
        ):
            supported.add("gradient_reduce_scatter")
            if requested.gradient_reduce_scatter == DType.MXFP8:
                compressed.add(weight.path)
            else:
                compressed.discard(weight.path)
        for field, value in requested.to_dict().items():
            actual = getattr(weight.policy, field)
            if field not in supported and value != actual:
                raise ValueError(
                    f"{name}: {field}={value} is unsupported by this backend; expected {actual}"
                )
        if weight.layer is not None:
            if requested.forward != requested.backward:
                raise ValueError(
                    f"{name}: this layer requires equal forward and backward operand dtypes"
                )
            if requested.forward not in (DType.FP32, DType.FP16, DType.BF16):
                raise ValueError(f"{name}: operand compute requires fp32, fp16 or bf16")
            if any(
                isinstance(rule, ParameterNumerics)
                or {"forward", "backward"}.intersection(rule)
                for rule in map(overrides.__getitem__, rules)
            ):
                assert weight.operand is not None
                updates.append(
                    (weight.layer, weight.operand, requested.forward.as_torch())
                )
        result[name] = requested
    if compressed != getattr(model, "_mxfp8_gradients", set()):
        if configured is not None:
            raise ValueError("configure gradient reduction before sharding the model")
        setattr(model, "_mxfp8_gradients", compressed)
        if compressed:
            setattr(model, "_fsdp_wire_layout", parallelism)
        else:
            del model._fsdp_wire_layout
    for layer, operand, dtype in updates:
        layer.compute_dtypes[operand] = dtype
    return result
