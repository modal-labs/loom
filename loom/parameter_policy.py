"""Resolve per-weight numerical formats against a constructed model."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .layers import Linear, LoRALinear
from .layers.expert_lora import ExpertLoRA
from .layers.linear import _LinearFactors
from .models.gpt_oss.packed import PackedExperts
from .numerics import DType, ParameterNumerics
from .parallelism import Parallelism


@dataclass
class _Weight:
    tensor: torch.Tensor
    policy: ParameterNumerics
    layer: Linear | LoRALinear | _LinearFactors | ExpertLoRA | None = None
    operand: str | None = None


def _model_weights(model: nn.Module, parallelism: Parallelism) -> dict[str, _Weight]:
    operands = {}
    sharded = (
        set(model.expert_sharded_parameters())
        if hasattr(model, "expert_sharded_parameters")
        else set()
    )
    declared = getattr(model, "weight_operand_dtypes", {})
    weights = {}
    for path, module in model.named_modules(remove_duplicate=False):
        prefix = f"{path}." if path else ""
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
            for slot in range(expert.num_adapters):
                factors = expert.adapter_for_slot(slot)
                group = "" if slot == 0 else f"extra_adapters.{slot - 1}."
                for factor in ("gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B"):
                    projection, letter = factor.split("_")
                    name = f"{prefix}{group}{projection}_proj.lora_{letter}.weight"
                    operands[f"{prefix}expert_lora.{group}{factor}"] = (
                        name,
                        factors,
                        factor,
                        module.down_proj_bias.dtype,
                    )
        if isinstance(module, PackedExperts):
            policy = ParameterNumerics(
                storage=DType.MXFP4,
                forward=module.forward_dtype,
                backward=DType.BF16
                if module.forward_dtype == DType.BF16
                else DType.MXFP8,
                master=None,
                gradient=None,
            )
            for name in ("gate_up_proj", "down_proj"):
                weights[prefix + name] = _Weight(
                    getattr(module, name + "_blocks"), policy
                )

    for path, param in model.named_parameters(remove_duplicate=False):
        name, layer, operand, dtype = operands.get(
            path, (path, None, None, param.dtype)
        )
        if name in weights:
            raise ValueError(f"duplicate canonical numerical policy name {name!r}")
        dtype = declared.get(name, dtype)
        if layer is not None:
            dtype = layer.compute_dtypes.get(operand, dtype)
        storage = DType.from_torch(param.dtype)
        compute = DType.from_torch(dtype)
        gradient = storage if param.requires_grad else None
        replicas = parallelism.world_size // (parallelism.ep if param in sharded else 1)
        weights[name] = _Weight(
            param,
            ParameterNumerics(
                storage=storage,
                forward=compute,
                backward=compute,
                master=DType.FP32 if gradient == DType.FP32 else None,
                gradient=gradient,
                gradient_all_reduce=gradient if replicas > 1 else None,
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
    if isinstance(model, DistributedDataParallel):
        replicas = torch.distributed.get_world_size(model.process_group)
        parallelism = parallelism or Parallelism(dp=replicas)
        parallelism.validate_runtime(replicas)
        model = model.module
    parallelism = parallelism or Parallelism()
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
                isinstance(overrides[s], ParameterNumerics)
                or {"forward", "backward"}.intersection(overrides[s])
                for s in rules
            ):
                updates.append(
                    (weight.layer, weight.operand, requested.forward.as_torch())
                )
        result[name] = requested
    for layer, operand, dtype in updates:
        layer.compute_dtypes[operand] = dtype
    return result
