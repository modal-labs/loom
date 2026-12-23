"""Linear projections and LoRA adapters."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Literal, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from ..flops import FlopBatch, FlopCount
from ..kernels.lora import NormReplay, lora_linear
from ..numerics import DType
from ..tracing import adapter_range
from .adapter_routing import AdapterRouting, current_adapter_routing
from .lora_config import LoRAConfig

if TYPE_CHECKING:
    from ..kernels.rounding import RoundingKey


@dataclass
class _NormReplay:
    current: tuple[Tensor, Tensor, Callable[[Tensor], Tensor]] | None = None


_replay: ContextVar[_NormReplay | None] = ContextVar("loom_norm_replay", default=None)


@contextmanager
def replay_lora_inputs() -> Generator[None]:
    """Allow projections to recover normalized inputs from saved residuals."""
    token = _replay.set(_NormReplay())
    try:
        yield
    finally:
        _replay.reset(token)


def normalized_input(x: Tensor, normalize: Callable[[Tensor], Tensor]) -> Tensor:
    out = normalize(x)
    replay = _replay.get()
    if replay is not None:
        # The first frozen embedding has no norm backward to share a save with.
        replay.current = (out, x, normalize) if x.requires_grad else None
    return out


def _replay_input(x: Tensor, weight: Tensor) -> NormReplay | None:
    replay = _replay.get()
    if replay is not None and replay.current is not None and weight.requires_grad:
        out, residual, normalize = replay.current
        # Q/K/V share one tensor. Expert A sees a flattened view of another.
        if (
            x.numel() == out.numel()
            and x.dtype == out.dtype
            and x.is_contiguous()
            and out.is_contiguous()
            and x.is_set_to(out.view_as(x))
            and not torch.is_autocast_enabled(x.device.type)
        ):
            return residual.detach(), normalize
    return None


def project_lora_a(x: Tensor, weight: Tensor) -> Tensor:
    return lora_linear(x, weight, replay=_replay_input(x, weight))


def linear_batch_invariant(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    # With BF16 bias, cuBLASLt can round a one-row projection differently
    # even with split-K disabled. Keep single tokens on the multi-row path.
    if x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == x.size(-1) > 0:
        rows = F.pad(x.reshape(1, -1), (0, 0, 0, 1))
        return F.linear(rows, weight, bias)[:1].view(*x.shape[:-1], weight.size(0))
    return F.linear(x, weight, bias)


def _project(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    operand_dtype: torch.dtype | None = None,
) -> Tensor:
    if isinstance(weight, BlockScaledTensor):
        if weight.format is not DType.FP8_BLOCK or bias is not None or operand_dtype:
            raise ValueError("Packed linear requires a bias-free FP8 block weight")
        from ..kernels.fp8_block import FP8BlockMatmul

        return FP8BlockMatmul.apply(input, weight.blocks, weight.scales)
    if operand_dtype is None:
        if bias is not None:
            return linear_batch_invariant(input, weight, bias)
        # Narrow gates (e.g. GDN decay and beta) have the same geometry as
        # LoRA A. Only their weight gradient may split the token reduction.
        if weight.requires_grad and weight.size(0) <= 64:
            return lora_linear(input, weight)
        return F.linear(input, weight)
    if bias is not None:
        raise ValueError("Weight operand overrides require a bias-free projection")
    with torch.autocast(input.device.type, enabled=False):
        return F.linear(input.to(operand_dtype), weight.to(operand_dtype)).to(
            input.dtype
        )


def linear_flops(
    batch: FlopBatch,
    inputs: int,
    outputs: int,
    *,
    input_grad: bool,
    rank: int = 0,
    rows: int | None = None,
) -> FlopCount:
    """A base projection and optional rank-R update on the same input."""
    rows = batch.tokens if rows is None else rows
    base = batch.gemm(
        rows, inputs, outputs, input_grad=input_grad, weight_grad=batch.train_base
    )
    if not rank:
        return base
    a = batch.gemm(rows, inputs, rank, input_grad=input_grad, weight_grad=True)
    # Even at a frozen input, B needs an input gradient to train A.
    b = batch.gemm(rows, rank, outputs, input_grad=True, weight_grad=True)
    return base + a + b


class Linear(nn.Linear):
    """An nn.Linear with optional operand precision and FP32 output.

    Operand overrides keep the input dtype unless fp32_output is set. Storage
    and accumulated gradients keep the dtype of the original weight parameter.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        fp32_output: bool = False,
    ) -> None:
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        self.compute_dtypes: dict[str, torch.dtype] = {}
        self.fp32_output = fp32_output

    def flop_count(self, batch: FlopBatch, *, input_grad: bool = True) -> FlopCount:
        """Estimate this projection with the supplied logical adapter, if any."""
        return linear_flops(
            batch,
            self.in_features,
            self.out_features,
            input_grad=input_grad,
            rank=batch.lora.rank if batch.lora else 0,
        )

    def forward(self, input: Tensor) -> Tensor:
        if self.fp32_output:
            return _fp32_linear(self, input)
        return _project(
            input, self.weight, self.bias, self.compute_dtypes.get("weight")
        )


class MXFP8Linear(Linear):
    """Use block-scaled GEMMs while keeping BF16 parameters and gradients."""

    def __init__(self, source: nn.Linear, key: RoundingKey) -> None:
        super().__init__(
            source.in_features, source.out_features, bias=False, device="meta"
        )
        self.weight = source.weight
        self.bias = source.bias
        self.training = source.training
        self.training_grad_key: RoundingKey | None = key

    def forward(self, input: Tensor) -> Tensor:
        if self.training_grad_key is None:
            return super().forward(input)
        from ..kernels.mxfp8_linear import mxfp8_linear

        out = mxfp8_linear(input, self.weight, grad_key=self.training_grad_key)
        return out if self.bias is None else out + self.bias


class FP8BlockLinear(BlockScaledModule, Linear):
    """Bias-free linear backed by a frozen 128×128 block-scaled checkpoint."""

    backward_dtype = DType.BF16

    def __init__(self, weight: BlockScaledTensor) -> None:
        if weight.format is not DType.FP8_BLOCK or weight.ndim != 2:
            raise ValueError("Expected an FP8 block weight matrix")
        n, k = weight.shape
        super().__init__(k, n, bias=False, device="meta")
        self.weight = nn.Parameter(weight, requires_grad=False)


def active_factor(
    weight: Tensor, rank: int, axis: Literal[-2, -1], padded_rank: int = 0
) -> Tensor:
    """Select the live rank of A [..., R, in] or B [..., out, R] before padding."""
    if rank != weight.size(axis):
        # An empty slice must leave the gradient unset so Adam skips this leaf.
        if not rank:
            weight = weight.detach()
        weight = weight.narrow(axis, 0, rank)
    if padded_rank <= rank:
        return weight
    pad = padded_rank - rank
    return F.pad(weight, (0, 0, 0, pad) if axis == -2 else (0, pad))


def stack_factors(factors: list[Tensor]) -> Tensor:
    return factors[0].unsqueeze(0) if len(factors) == 1 else torch.stack(factors)


class _LinearFactors(nn.Module):
    def __init__(self, base: nn.Linear, rank: int) -> None:
        super().__init__()
        options = {"bias": False, "dtype": torch.float32, "device": base.weight.device}
        self.compute_dtypes: dict[str, torch.dtype] = {}
        self.lora_A = nn.Linear(base.in_features, rank, **options)
        self.lora_B = nn.Linear(rank, base.out_features, **options)
        self.rank = rank
        nn.init.zeros_(self.lora_B.weight)
        if not rank:
            self.requires_grad_(False)

    @property
    def lora_alpha(self) -> int:
        return self.rank

    def active_weights(self, *, padded_rank: int = 0) -> tuple[Tensor, Tensor]:
        """Use only the active rank while keeping the original FP32 parameters."""
        return (
            active_factor(self.lora_A.weight, self.rank, -2, padded_rank),
            active_factor(self.lora_B.weight, self.rank, -1, padded_rank),
        )


def _has_custom_forward(layer: nn.Module) -> bool:
    return bool(
        "forward" in vars(layer)
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
    )


def can_bypass_forward(layer: nn.Module) -> bool:
    """Direct projections must respect instance overrides and PyTorch hooks."""
    hooks = nn.modules.module
    return not (
        _has_custom_forward(layer)
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


class LoRALinear(_LinearFactors, BlockScaledModule):
    """A linear projection plus a unit-scaled FP32 adapter. attach_lora freezes the base."""

    bias: nn.Parameter | None
    lora_target: str | None = None

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        *,
        projection: str = "linear",
        num_adapters: int = 1,
        slot_ranks: tuple[int, ...] | None = None,
    ) -> None:
        if rank < 1 or num_adapters < 1:
            raise ValueError("LoRA rank and number of adapters must be positive")
        if type(base) not in (nn.Linear, Linear, FP8BlockLinear) or _has_custom_forward(
            base
        ):
            raise ValueError(
                "LoRA requires a plain nn.Linear or Loom Linear without custom forward or hooks"
            )
        ranks = slot_ranks if slot_ranks is not None else (rank,) * num_adapters
        if len(ranks) != num_adapters or min(ranks) < 0 or not any(ranks):
            raise ValueError(
                "Expected one nonnegative rank per slot and at least one active slot"
            )
        super().__init__(base, ranks[0])
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        if isinstance(base, FP8BlockLinear):
            self.backward_dtype = base.backward_dtype
        self.register_parameter("bias", base.bias)
        self.projection = projection
        self.fp32_output = False
        if isinstance(base, Linear):
            self.fp32_output = base.fp32_output
            self.compute_dtypes.update(base.compute_dtypes)
        self.num_adapters = num_adapters
        self.padded_rank = (max(ranks) + 7) // 8 * 8
        self.extra_adapters = nn.ModuleList(_LinearFactors(base, r) for r in ranks[1:])

    def flop_count(self, batch: FlopBatch, *, input_grad: bool = True) -> FlopCount:
        """Use the projection's target group and the requested logical rank."""
        adapter = batch.lora
        rank = adapter.rank if adapter else 0
        if adapter and self.lora_target:
            rank = adapter.rank_for(self.lora_target, self.projection)
        return linear_flops(
            batch,
            self.in_features,
            self.out_features,
            input_grad=input_grad,
            rank=rank,
        )

    def adapter_for_slot(self, slot: int) -> _LinearFactors:
        if not 0 <= slot < self.num_adapters:
            raise ValueError("dense LoRA slot out of range")
        return (
            self if slot == 0 else cast(_LinearFactors, self.extra_adapters[slot - 1])
        )

    def packed_weights(self, routing: AdapterRouting) -> tuple[Tensor, Tensor]:
        """One grouped projection bank with a fixed K across changes to the pack."""
        a, b = [], []
        for slot, _, _ in routing.spans:
            factors = self.adapter_for_slot(slot)
            left, right = factors.active_weights(padded_rank=self.padded_rank)
            a.append(left)
            b.append(right)
        return stack_factors(a), stack_factors(b)

    def _has_overrides(self) -> bool:
        # Use the same projection path regardless of which slots are in this pack.
        return bool(self.compute_dtypes) or (
            self.num_adapters > 1 and any(f.compute_dtypes for f in self.extra_adapters)
        )

    def _update(self, x: Tensor, factors: _LinearFactors) -> Tensor:
        if not factors.rank:
            return x.new_zeros(()).expand(*x.shape[:-1], self.out_features)
        a, b = factors.active_weights()
        overrides = factors.compute_dtypes
        adapt_precision = "lora_A" in overrides or "lora_B" in overrides
        # Explicit arithmetic wins over an enclosing AMP scope. Leave the base
        # projection and the default adapter path in the caller's AMP context.
        with (
            torch.autocast(x.device.type, enabled=False)
            if adapt_precision
            else nullcontext()
        ):
            a_dtype = overrides.get("lora_A", x.dtype)
            b_dtype = overrides.get("lora_B", x.dtype)
            with adapter_range(f"{self.projection}.A"):
                reduced = project_lora_a(x.to(a_dtype), a.to(a_dtype))
            with adapter_range(f"{self.projection}.B"):
                if self.fp32_output:
                    return _eager_fp32_linear(reduced, b, b_dtype)
                if adapt_precision:
                    reduced = reduced.to(b_dtype)
                update = F.linear(reduced, b.to(b_dtype))
                return update.to(x.dtype) if adapt_precision else update

    def forward(self, x: Tensor) -> Tensor:
        if self.fp32_output:
            return _fp32_linear(self, x)
        routing = current_adapter_routing()
        if routing is not None and x.numel() and not self._has_overrides():
            return _packed_projections(x, (self,), routing)[0]
        base = _project(x, self.weight, self.bias, self.compute_dtypes.get("weight"))
        return self._add_adapters(x, base, routing)

    def _add_adapters(
        self, x: Tensor, base: Tensor, routing: AdapterRouting | None
    ) -> Tensor:
        if routing is None or not x.numel():
            return base + self._update(x, self)
        # A grouped GEMM has one operand dtype. Explicit factor policies can
        # differ across adapters, so project each contiguous adapter span once.
        spans = routing.spans
        chunks = x.flatten(0, -2).split([stop - start for _, start, stop in spans])
        updates = [
            self._update(rows, self.adapter_for_slot(slot))
            for rows, (slot, _, _) in zip(chunks, spans, strict=True)
        ]
        return base + torch.cat(updates).view_as(base)


def _eager_fp32_linear(
    x: Tensor, weight: Tensor, dtype: torch.dtype | None, bias: Tensor | None = None
) -> Tensor:
    # Apply any operand rounding before the projection, never to the result.
    if dtype is not None:
        x, weight = x.to(dtype), weight.to(dtype)
    return F.linear(x.float(), weight.float(), None if bias is None else bias.float())


def _fp32_linear(layer: Linear | LoRALinear, x: Tensor) -> Tensor:
    """Keep the projection accumulator in FP32, including the LoRA update."""
    from .head import project_head, supports_head_projection

    with torch.autocast(x.device.type, enabled=False):
        routing = current_adapter_routing()
        if supports_head_projection(layer, x):
            rows = x.reshape(-1, x.size(-1))
            logits = project_head(layer, rows, route=routing)
            return logits.view(*x.shape[:-1], layer.out_features)

        base = _eager_fp32_linear(
            x, layer.weight, layer.compute_dtypes.get("weight"), layer.bias
        )
        if isinstance(layer, LoRALinear):
            return layer._add_adapters(x.float(), base, routing)
        return base


@dataclass(frozen=True, slots=True)
class BF16Adapters:
    """Active LoRA factors, grouped when an adapter schedule is present."""

    weight: Tensor
    a: Tensor
    b: Tensor
    ends: Tensor | None = None

    def project_a(self, rows: Tensor, paired: BF16Adapters | None = None) -> Tensor:
        a = self.a if paired is None else torch.cat((self.a, paired.a), dim=-2)
        if self.ends is None:
            return project_lora_a(rows, a)
        from ..kernels.grouped_linear import grouped_linear

        return grouped_linear(rows, a, self.ends)

    def project(self, rows: Tensor, low: Tensor) -> Tensor:
        out = _project(rows, self.weight)
        if self.ends is None:
            return out.addmm_(low, self.b.T)
        from ..kernels.grouped_linear import grouped_linear

        return grouped_linear(low, self.b, self.ends, residual=out)


def _plain_bf16(
    layer: nn.Linear | LoRALinear, *, allow_fp8_block: bool = False
) -> bool:
    # Callers that combine base weights directly require dense BF16.
    if isinstance(layer.weight, BlockScaledTensor) and (
        not allow_fp8_block or layer.weight.format != DType.FP8_BLOCK
    ):
        return False
    if layer.weight.dtype != torch.bfloat16 or layer.bias is not None:
        return False
    overrides = (
        layer._has_overrides()
        if isinstance(layer, LoRALinear)
        else getattr(layer, "compute_dtypes", None)
    )
    return not overrides and can_bypass_forward(layer)


def trainable_bf16_weight(layer: nn.Module) -> Tensor | None:
    """Only bypass plain trainable projections with default operand precision."""
    if not isinstance(layer, nn.Linear) or type(layer) not in (nn.Linear, Linear):
        return None
    return layer.weight if layer.weight.requires_grad and _plain_bf16(layer) else None


def bf16_adapters(
    layer: nn.Module, rows: int, *, allow_fp8_block: bool = False
) -> BF16Adapters | None:
    """Only bypass plain frozen projections with default operand precision."""
    if (
        type(layer) is not LoRALinear
        or layer.weight.requires_grad
        or not _plain_bf16(layer, allow_fp8_block=allow_fp8_block)
    ):
        return None
    routing = current_adapter_routing()
    if routing is None:
        if not layer.rank:
            return None
        left, right = layer.active_weights()
        return BF16Adapters(layer.weight, left.bfloat16(), right.bfloat16())
    if (
        not routing.spans
        or routing.slots.numel() != rows
        or not layer.weight.is_cuda
        or torch.cuda.get_device_capability(layer.weight.device)[0] < 9
        or layer.in_features % 8
        or layer.out_features % 8
    ):
        return None

    a, b = layer.packed_weights(routing)
    return BF16Adapters(layer.weight, a.bfloat16(), b.bfloat16(), routing.ends)


def _packed_projections(
    x: Tensor, layers: tuple[LoRALinear, ...], routing: AdapterRouting
) -> tuple[Tensor, ...]:
    """Share the input read and dX reduction for projections with the same input."""
    from ..kernels.grouped_linear import grouped_linear

    if x.numel() // x.size(-1) != routing.slots.numel():
        raise ValueError("dense LoRA requires one adapter slot per input row")
    bases = tuple(_project(x, layer.weight, layer.bias) for layer in layers)
    banks = [layer.packed_weights(routing) for layer in layers]
    weights = [a for a, _ in banks]
    left = torch.cat(weights, dim=1) if len(weights) > 1 else weights[0]
    name = "qkv" if len(layers) > 1 else layers[0].projection
    with adapter_range(f"{name}.A"):
        rows = x.flatten(0, -2)
        low = grouped_linear(rows, left, routing.ends, replay=_replay_input(rows, left))
    parts = low.split([a.size(1) for a in weights], dim=1)
    results = []
    for layer, base, part, (_, b) in zip(layers, bases, parts, banks, strict=True):
        with adapter_range(f"{layer.projection}.B"):
            result = grouped_linear(part, b, routing.ends, residual=base.flatten(0, -2))
            results.append(result.view_as(base))
    return tuple(results)


def project_lora_qkv(
    x: Tensor, projections: tuple[nn.Module, ...]
) -> tuple[Tensor, ...]:
    """Stack LoRA A factors for Q/K/V and any gates sharing the same input."""
    routing = current_adapter_routing()
    if (
        routing is not None
        and x.numel()
        and not torch.is_autocast_enabled(x.device.type)
        and all(
            type(p) is LoRALinear and can_bypass_forward(p) and not p._has_overrides()
            for p in projections
        )
    ):
        return _packed_projections(
            x, cast(tuple[LoRALinear, ...], projections), routing
        )
    return tuple(proj(x) for proj in projections)


def project_attention_qkv(
    x: Tensor, projections: tuple[nn.Module, nn.Module, nn.Module]
) -> tuple[Tensor, ...]:
    """Select stacked A for frozen BF16 multi-adapter attention on CUDA."""
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and all(
            type(p) is LoRALinear
            and p.weight.dtype == torch.bfloat16
            and not p.weight.requires_grad
            for p in projections
        )
    ):
        routing = current_adapter_routing()
        if routing is not None and routing.spans:
            return project_lora_qkv(x, projections)
    return tuple(proj(x) for proj in projections)


def attach_lora(model: nn.Module, rank: int, *, num_adapters: int = 1) -> None:
    """Freeze the model and attach trainable adapters to its named linear targets."""
    targets = getattr(model, "lora_targets", ())
    if not targets:
        raise ValueError("Set lora_targets on the model to use a positive LoRA rank")
    layers = {
        path: module
        for path, module in model.named_modules()
        if path and path.rsplit(".", 1)[-1] in targets
    }
    missing = set(targets) - {path.rsplit(".", 1)[-1] for path in layers}
    if missing:
        raise ValueError(f"LoRA targets did not match linear layers: {sorted(missing)}")
    replacements = {
        path: LoRALinear(
            base, rank, projection=path.rsplit(".", 1)[-1], num_adapters=num_adapters
        )
        for path, base in layers.items()
    }
    model.requires_grad_(False)
    for path, adapter in replacements.items():
        model.set_submodule(path, adapter)
    setattr(model, "num_adapters", num_adapters)
    setattr(model, "lora_adapters", (LoRAConfig(rank),) * num_adapters)


def attach_configured_lora(
    model: nn.Module, configs: tuple[LoRAConfig, ...], *, expert_bank: bool = False
) -> None:
    """Create precisely the requested attention, feed-forward and unembedding adapters."""
    targets = {
        "train_attn": getattr(model, "lora_attention_targets", ()),
        "train_mlp": getattr(model, "lora_mlp_targets", ()),
        "train_unembed": (getattr(model, "lora_unembed_target", "lm_head"),),
    }
    matched = {"train_mlp"} if expert_bank else set()
    attention = set()
    replacements = {}
    for path, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        for field, patterns in targets.items():
            if any(
                fnmatchcase(path, pattern) or fnmatchcase(path, "*." + pattern)
                for pattern in patterns
            ):
                name = path.rsplit(".", 1)[-1]
                ranks = tuple(c.rank_for(field, name) for c in configs)
                if any(ranks):
                    replacements[path] = LoRALinear(
                        module,
                        max(ranks),
                        projection=name,
                        num_adapters=len(ranks),
                        slot_ranks=ranks,
                    )
                    replacements[path].lora_target = field
                    matched.add(field)
                    if field == "train_attn":
                        attention.add(name)
                break
    for config in configs:
        config.validate_targets(matched, attention)
    model.requires_grad_(False)
    for path, adapter in replacements.items():
        model.set_submodule(path, adapter)
    setattr(model, "lora_targets", tuple(replacements))
    setattr(model, "lora_adapters", configs)
    setattr(model, "num_adapters", len(configs))
