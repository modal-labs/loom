"""Linear projections and LoRA adapters."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from ..flops import FlopBatch, FlopCount
from ..kernels.autograd import Function, FunctionCtx
from ..numerics import DType
from ..tracing import adapter_range
from .adapter_routing import current_adapter_routing
from .lora_config import LoRAConfig

if TYPE_CHECKING:
    from ..kernels.rounding_rng import SeedGenerator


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


class _ReplayContext(FunctionCtx[Tensor, Tensor]):
    normalize: Callable[[Tensor], Tensor]


class _ReplayLinear(Function):
    """Use the normal input edge for dX. Only dA needs to replay normalization."""

    @staticmethod
    def forward(
        ctx: _ReplayContext,
        x: Tensor,
        weight: Tensor,
        residual: Tensor,
        normalize: Callable[[Tensor], Tensor],
    ) -> Tensor:
        ctx.save_for_backward(weight, residual)
        ctx.normalize = normalize
        return F.linear(x, weight)

    @staticmethod
    def backward(
        ctx: _ReplayContext, grad: Tensor
    ) -> tuple[Tensor, Tensor, None, None]:
        weight, residual = ctx.saved_tensors
        rows = ctx.normalize(residual).reshape(-1, weight.size(1))
        return grad @ weight, grad.reshape(-1, weight.size(0)).T @ rows, None, None


def project_lora_a(x: Tensor, weight: Tensor) -> Tensor:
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
            return _ReplayLinear.apply(x, weight, residual.detach(), normalize)
    return F.linear(x, weight)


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
        return F.linear(input, weight, bias)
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
    """An nn.Linear with optional operand precision on a bias-free weight.

    The result stays in the input dtype when an override is active. Storage and
    accumulated gradients keep the dtype of the original weight parameter.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        self.compute_dtypes: dict[str, torch.dtype] = {}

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
        return _project(
            input, self.weight, self.bias, self.compute_dtypes.get("weight")
        )


class MXFP8Linear(Linear):
    """Use block-scaled GEMMs while keeping BF16 parameters and gradients."""

    def __init__(self, source: nn.Linear, rng: SeedGenerator) -> None:
        super().__init__(
            source.in_features, source.out_features, bias=False, device="meta"
        )
        self.weight = source.weight
        self.bias = source.bias
        self.training = source.training
        self.training_grad_rng: SeedGenerator | None = rng

    def forward(self, input: Tensor) -> Tensor:
        if self.training_grad_rng is None:
            return super().forward(input)
        from ..kernels.mxfp8_linear import mxfp8_linear

        out = mxfp8_linear(input, self.weight, grad_rng=self.training_grad_rng)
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

    def active_weights(self) -> tuple[Tensor, Tensor]:
        """Use only the active rank while keeping the original FP32 parameters."""
        a, b = self.lora_A.weight, self.lora_B.weight
        if self.rank == self.lora_A.out_features:
            return a, b
        if not self.rank:
            a, b = a.detach(), b.detach()
        return a.narrow(0, 0, self.rank), b.narrow(1, 0, self.rank)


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
        if (
            type(base) not in (nn.Linear, Linear, FP8BlockLinear)
            or "forward" in vars(base)
            or any(
                (
                    base._forward_hooks,
                    base._forward_pre_hooks,
                    base._backward_hooks,
                    base._backward_pre_hooks,
                )
            )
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
        self.overlap_lora = False
        self.fuse_lora_add = False
        if isinstance(base, Linear):
            self.compute_dtypes.update(base.compute_dtypes)
        self.num_adapters = num_adapters
        self.extra_adapters = nn.ModuleList(_LinearFactors(base, r) for r in ranks[1:])

    def flop_count(self, batch: FlopBatch, *, input_grad: bool = True) -> FlopCount:
        """Use the projection's target group and the requested logical rank."""
        adapter = batch.lora
        if adapter and self.lora_target and not getattr(adapter, self.lora_target):
            adapter = None
        return linear_flops(
            batch,
            self.in_features,
            self.out_features,
            input_grad=input_grad,
            rank=adapter.rank if adapter else 0,
        )

    def adapter_for_slot(self, slot: int) -> _LinearFactors:
        if not 0 <= slot < self.num_adapters:
            raise ValueError("dense LoRA slot out of range")
        return (
            self if slot == 0 else cast(_LinearFactors, self.extra_adapters[slot - 1])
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
                if adapt_precision:
                    reduced = reduced.to(b_dtype)
                update = F.linear(reduced, b.to(b_dtype))
                if adapt_precision:
                    update = update.to(x.dtype)
        return update

    def forward(self, x: Tensor) -> Tensor:
        routing = current_adapter_routing() if self.num_adapters > 1 else None
        if x.is_cuda and (self.overlap_lora or routing is not None):
            result = _contiguous_projections(x, (self,))
            if result is not None:
                return result[0]
        base = _project(x, self.weight, self.bias, self.compute_dtypes.get("weight"))
        if routing is None or len(routing.spans) == 1:
            factors = (
                self if routing is None else self.adapter_for_slot(routing.spans[0][0])
            )
            if not factors.rank:
                return base.to(torch.promote_types(base.dtype, x.dtype))
            return base + self._update(x, factors)
        rows = x.reshape(-1, x.size(-1))
        if len(rows) != routing.slots.numel():
            raise ValueError("dense LoRA requires one adapter slot per input row")
        if not len(rows):
            return base
        # Split once so backward concatenates the local input gradients.
        # Independent slices would zero the entire gradient once per slot.
        widths = [end - start for _, start, end in routing.spans]
        chunks = rows.split(widths, dim=0)
        factors = [self.adapter_for_slot(slot) for slot, _, _ in routing.spans]
        if (
            base.dtype == x.dtype
            and not torch.is_autocast_enabled(x.device.type)
            and any(not f.rank for f in factors)
        ):
            base_chunks = base.reshape(-1, self.out_features).split(widths, dim=0)
            return torch.cat(
                [
                    b + self._update(chunk, f) if f.rank else b
                    for chunk, b, f in zip(chunks, base_chunks, factors, strict=True)
                ]
            ).reshape_as(base)
        updates = [
            self._update(chunk, f) for chunk, f in zip(chunks, factors, strict=True)
        ]
        return _add_adapter_updates(base, updates, self.fuse_lora_add)


@dataclass(frozen=True, slots=True)
class BF16Adapters:
    """Active LoRA factors in local row order. A CP shard may see just one."""

    weight: Tensor
    widths: tuple[int, ...]
    a: tuple[Tensor, ...]
    b: tuple[Tensor, ...]

    def project_a(self, rows: Tensor) -> tuple[Tensor, ...]:
        if len(self.a) == 1:
            return (project_lora_a(rows, self.a[0]),)
        return tuple(
            project_lora_a(part, a)
            for part, a in zip(rows.split(self.widths), self.a, strict=True)
        )

    def project(self, rows: Tensor, lows: tuple[Tensor, ...]) -> Tensor:
        """Accumulate each B projection directly into its slice of the base GEMM."""
        if len(lows) == 1:
            return F.linear(rows, self.weight).addmm_(lows[0], self.b[0].T)
        from ..kernels.lora_add import ProjectLoRASegments

        return ProjectLoRASegments.apply(rows, self.weight, self.widths, *lows, *self.b)


def _plain_bf16(layer: nn.Linear | LoRALinear) -> bool:
    hooks = nn.modules.module
    return not (
        layer.weight.dtype != torch.bfloat16
        or isinstance(layer.weight, BlockScaledTensor)
        or layer.bias is not None
        or getattr(layer, "compute_dtypes", None)
        or "forward" in vars(layer)
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def trainable_bf16_weight(layer: nn.Module) -> Tensor | None:
    """Only bypass plain trainable projections with default operand precision."""
    if not isinstance(layer, nn.Linear) or type(layer) not in (nn.Linear, Linear):
        return None
    return layer.weight if layer.weight.requires_grad and _plain_bf16(layer) else None


def bf16_adapters(layer: nn.Module, rows: int) -> BF16Adapters | None:
    """Only bypass plain frozen projections with default operand precision."""
    if (
        type(layer) is not LoRALinear
        or layer.weight.requires_grad
        or not _plain_bf16(layer)
    ):
        return None
    routing = current_adapter_routing() if layer.num_adapters > 1 else None
    spans = routing.spans if routing is not None else ((0, 0, rows),)
    if not spans or spans[-1][2] != rows:
        return None
    widths, a, b = [], [], []
    for slot, start, end in spans:
        factors = layer.adapter_for_slot(slot)
        if factors.compute_dtypes:
            return None
        # A disabled target contributes detached zero-width factors. Other
        # spans still replay their activations and train their active ranks.
        left, right = factors.active_weights()
        a.append(left.bfloat16())
        b.append(right.bfloat16())
        widths.append(end - start)
    if not any(left.size(0) for left in a):
        return None
    return BF16Adapters(layer.weight, tuple(widths), tuple(a), tuple(b))


def _add_adapter_updates(base: Tensor, updates: list[Tensor], fused: bool) -> Tensor:
    if len(updates) == 1:
        return base + updates[0].reshape_as(base)
    if (
        fused
        and base.is_cuda
        and base.is_contiguous()
        and len(updates) <= 4
        and base.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and all(u.is_contiguous() and u.dtype == base.dtype for u in updates)
    ):
        from ..kernels.lora_add import AddLoRASegments

        return AddLoRASegments.apply(base, *updates)
    return base + torch.cat(updates).reshape_as(base)


@lru_cache(maxsize=None)
def _projection_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def _grouped_updates(
    rows: Tensor, factors: list[tuple[_LinearFactors, ...]], ends: Tensor
) -> tuple[Tensor, ...]:
    """Batch the narrow projections by adapter and share the input read for QKV."""
    from ..kernels.moe.grouped_linear import grouped_linear

    banks = []
    for group in zip(*factors, strict=True):
        a, b = zip(*(f.active_weights() for f in group), strict=True)
        banks.append((torch.stack(a), torch.stack(b)))
    weights = [a for a, _ in banks]
    left = torch.cat(weights, dim=1) if len(weights) > 1 else weights[0]
    with adapter_range("qkv.A" if len(weights) > 1 else "lora.A"):
        low = grouped_linear(rows, left, ends)
    return tuple(
        grouped_linear(part, b, ends)
        for part, (_, b) in zip(
            low.split([a.size(1) for a in weights], dim=1), banks, strict=True
        )
    )


def _contiguous_projections(
    x: Tensor, layers: tuple[LoRALinear, ...]
) -> tuple[Tensor, ...] | None:
    """Compute contiguous adapter spans, optionally sharing their input read for Q/K/V."""
    if x.numel() == 0 or any(
        layer.num_adapters != layers[0].num_adapters
        or layer.in_features != x.shape[-1]
        or layer.weight.requires_grad
        for layer in layers
    ):
        return None
    routing = current_adapter_routing() if layers[0].num_adapters > 1 else None
    nrows = x.numel() // x.shape[-1]
    if routing is None:
        spans = ((0, 0, nrows),)
    elif routing.slots.numel() != nrows:
        raise ValueError("dense LoRA requires one adapter slot per input row")
    else:
        spans = routing.spans
    factors = [
        tuple(layer.adapter_for_slot(slot) for layer in layers) for slot, _, _ in spans
    ]
    # Preserve per-slot operand overrides, omitted projections and module hooks.
    if any(not f.rank for group in factors for f in group):
        return None
    if len(layers) > 1 and (
        torch.is_autocast_enabled(x.device.type)
        or any(
            "lora_A" in f.compute_dtypes or "lora_B" in f.compute_dtypes
            for group in factors
            for f in group
        )
        or any(
            layer._forward_hooks
            or layer._forward_pre_hooks
            or layer._backward_hooks
            or layer._backward_pre_hooks
            for layer in layers
        )
    ):
        return None

    side = None
    if x.is_cuda and all(layer.overlap_lora for layer in layers):
        caller = torch.cuda.current_stream(x.device)
        side = _projection_stream(x.device)
        # Fork before enqueueing the independent frozen weights on the caller.
        side.wait_stream(caller)
    bases = tuple(
        _project(x, layer.weight, layer.bias, layer.compute_dtypes.get("weight"))
        for layer in layers
    )
    # Use the same grouped reduction even for a single active span. cuBLAS
    # may otherwise change the reduction order with the number of rows.
    if (
        side is None
        and routing is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not torch.is_autocast_enabled("cuda")
        and all(
            f.rank == ref.rank and not f.compute_dtypes
            for group in factors
            for f, ref in zip(group, factors[0], strict=True)
        )
    ):
        deltas = _grouped_updates(x.flatten(0, -2), factors, routing.ends)
        return tuple(
            base + delta.view_as(base)
            for base, delta in zip(bases, deltas, strict=True)
        )
    with torch.cuda.stream(side) if side is not None else nullcontext():
        if side is not None:
            x.record_stream(side)
            for group in factors:
                for f in group:
                    f.lora_A.weight.record_stream(side)
                    f.lora_B.weight.record_stream(side)
        widths = [end - start for _, start, end in spans]
        chunks = x.reshape(nrows, x.shape[-1]).split(widths)
        outputs: list[list[Tensor]] = [[] for _ in layers]
        for chunk, group in zip(chunks, factors, strict=True):
            if len(layers) == 1:
                outputs[0].append(layers[0]._update(chunk, group[0]))
                continue
            with adapter_range("qkv.A"):
                # Materialize only the narrow factors. Checkpoints and FP32 masters
                # remain separate, so autograd routes each dA to the original parameter.
                weights = [f.active_weights() for f in group]
                weight = torch.cat([a.to(x.dtype) for a, _ in weights])
                reduced = project_lora_a(chunk, weight).split(
                    [f.rank for f in group], dim=-1
                )
            for i, (layer, low, (_, b)) in enumerate(
                zip(layers, reduced, weights, strict=True)
            ):
                with adapter_range(f"{layer.projection}.B"):
                    outputs[i].append(F.linear(low, b.to(x.dtype)))
        # With fusion the caller reads each span directly. Otherwise pack on
        # the producer stream so the copy can overlap the frozen projection.
        for i, (layer, parts) in enumerate(zip(layers, outputs, strict=True)):
            if not layer.fuse_lora_add and len(parts) > 1:
                outputs[i] = [torch.cat(parts)]
    if side is not None:
        # Each autograd node inherits its forward stream. The addition on the
        # caller joins the branches, and autograd orders their adjoints in backward.
        caller.wait_stream(side)
        for parts in outputs:
            for delta in parts:
                delta.record_stream(caller)
    return tuple(
        _add_adapter_updates(base, parts, layer.fuse_lora_add)
        for base, parts, layer in zip(bases, outputs, layers, strict=True)
    )


def project_lora_qkv(
    x: Tensor, projections: tuple[nn.Module, ...]
) -> tuple[Tensor, ...]:
    """Stack LoRA A factors for Q/K/V and any gates sharing the same input."""
    # Use ordinary module calls for wrappers, customized forwards, or global
    # hooks so instrumentation, materialization and replacement outputs still run.
    hooks = nn.modules.module
    if all(
        type(p) is LoRALinear and "forward" not in vars(p) for p in projections
    ) and not (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    ):
        results = _contiguous_projections(x, cast(tuple[LoRALinear, ...], projections))
        if results is not None:
            return results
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
            and p.num_adapters > 1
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
    matched: set[str] = set()
    replacements = {}
    for path, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        for field, patterns in targets.items():
            if any(
                fnmatchcase(path, pattern) or fnmatchcase(path, "*." + pattern)
                for pattern in patterns
            ):
                ranks = tuple(c.rank if getattr(c, field) else 0 for c in configs)
                if any(ranks):
                    replacements[path] = LoRALinear(
                        module,
                        max(ranks),
                        projection=path.rsplit(".", 1)[-1],
                        num_adapters=len(ranks),
                        slot_ranks=ranks,
                    )
                    replacements[path].lora_target = field
                    matched.add(field)
                break
    if expert_bank:
        matched.add("train_mlp")
    for config in configs:
        config.validate_targets(matched)
    model.requires_grad_(False)
    for path, adapter in replacements.items():
        model.set_submodule(path, adapter)
    setattr(model, "lora_targets", tuple(replacements))
    setattr(model, "lora_adapters", configs)
    setattr(model, "num_adapters", len(configs))
