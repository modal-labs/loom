"""Keep CUDA graph addresses stable across weight reloads and E-FSDP all-gathers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..kernels.moe.torch_mlp import ReloadableWeight
from ..kernels.moe.weights.blockscaled import NativePeerWeight
from ..kernels.moe.weights.fp8_block import FP8BlockWeight
from .moe_config import MoEGradKeys

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..kernels.moe.cute_mlp import ExpertWeight
    from ..kernels.moe.routing.rows import ExpertOutputNorm


def _same_operand(a: ExpertWeight, b: ExpertWeight) -> bool:
    if a is b:
        return True
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        # A transposed parameter can be a fresh view on each forward.
        return type(a) is type(b) and a.dtype == b.dtype and a.is_set_to(b)
    if isinstance(a, FP8BlockWeight) and isinstance(b, FP8BlockWeight):
        if a.format != b.format:
            return False
        lhs, rhs = a.parts, b.parts
        return len(lhs) == len(rhs) and all(
            x.is_set_to(y) for x, y in zip(lhs, rhs, strict=True)
        )
    if isinstance(a, ReloadableWeight) and isinstance(b, ReloadableWeight):
        # A decoder can also bind a fresh loader to the same frozen bank.
        left, right = a.load, b.load
        return (
            isinstance(left, partial)
            and isinstance(right, partial)
            and left.func == right.func
            and left.args == right.args
            and left.keywords == right.keywords
        )
    return False


@dataclass(frozen=True, slots=True)
class ExpertWeights:
    """Only the operands that persist across microbatches. Never retain routes."""

    gate_up: ExpertWeight
    down: ExpertWeight
    gate_up_bias: Tensor | None
    down_bias: Tensor | None
    output_norm: ExpertOutputNorm | None = None
    grad_keys: MoEGradKeys = MoEGradKeys()

    @property
    def norm_eps(self) -> float | None:
        return self.output_norm.eps if self.output_norm is not None else None

    def vectors(self) -> tuple[Tensor | None, ...]:
        weight = self.output_norm.weight if self.output_norm is not None else None
        return self.gate_up_bias, self.down_bias, weight

    def parameters(self) -> tuple[Tensor, ...]:
        return tuple(
            p
            for p in (self.gate_up, self.down, *self.vectors())
            if isinstance(p, Tensor) and p.requires_grad
        )

    def map_weights(
        self,
        operand: Callable[[ExpertWeight], ExpertWeight],
        leaf: Callable[[Tensor], Tensor],
    ) -> ExpertWeights:
        norm = self.output_norm
        return ExpertWeights(
            operand(self.gate_up),
            operand(self.down),
            leaf(self.gate_up_bias) if self.gate_up_bias is not None else None,
            leaf(self.down_bias) if self.down_bias is not None else None,
            norm._replace(weight=leaf(norm.weight)) if norm is not None else None,
            self.grad_keys,
        )

    def for_capture(self) -> ExpertWeights:
        # Preserve storage, but do not reuse the AccumulateGrad nodes created
        # on the training stream during discovery.
        return self.map_weights(
            lambda w: _leaf(w) if isinstance(w, Tensor) else w, _leaf
        )

    def matches(self, other: ExpertWeights, *, staged: bool = False) -> bool:
        for site in fields(MoEGradKeys):
            a = getattr(self.grad_keys, site.name)
            b = getattr(other.grad_keys, site.name)
            if a is not b and (a is None or not a.same_site(b)):
                return False
        if self.norm_eps != other.norm_eps:
            return False
        # Staged graphs copy weights into the captured addresses on every call.
        return staged or (
            _same_operand(self.gate_up, other.gate_up)
            and _same_operand(self.down, other.down)
            and all(
                a is b for a, b in zip(self.vectors(), other.vectors(), strict=True)
            )
        )


def _leaf(p: Tensor, *, clone: bool = False) -> Tensor:
    leaf = p.detach()
    if clone:
        leaf = leaf.clone()
    leaf.requires_grad_(p.requires_grad)
    # detach() drops a BF16 projection's FP32 gradient override.
    if p.requires_grad:
        leaf.grad_dtype = p.grad_dtype
    return leaf


def _buffer_leaf(p: Tensor) -> Tensor:
    return _leaf(p, clone=True)


def _operand(op: BlockScaledOperand) -> BlockScaledOperand:
    return replace(op, qdata=op.qdata.clone(), scale=op.scale.clone())


def _buffer(bank: ExpertWeight) -> ExpertWeight:
    if isinstance(bank, ReloadableWeight):
        bank = bank.load()
    if isinstance(bank, FP8BlockWeight):
        return FP8BlockWeight(*map(_buffer_leaf, bank.parts))
    if isinstance(bank, Tensor):
        return _buffer_leaf(bank)
    if isinstance(bank, NativePeerWeight):
        outer = bank.expert_scales
        return replace(
            bank,
            forward_operand=_operand(bank.forward_operand),
            expert_scales=outer.clone() if outer is not None else None,
            reload=None,
        )
    raise TypeError(f"Unsupported E-FSDP graph bank {type(bank).__name__}")


def _copy_bank(dst: ExpertWeight, src: ExpertWeight) -> None:
    if isinstance(src, ReloadableWeight):
        src = src.load()
    if isinstance(dst, Tensor) and isinstance(src, Tensor):
        dst.copy_(src)
    elif isinstance(dst, FP8BlockWeight) and isinstance(src, FP8BlockWeight):
        for target, source in zip(dst.parts, src.parts, strict=True):
            target.copy_(source)
    elif (
        isinstance(dst, NativePeerWeight)
        and isinstance(src, NativePeerWeight)
        and src.operand_formats == dst.operand_formats
    ):
        dst.forward_operand.qdata.copy_(src.forward_operand.qdata)
        dst.forward_operand.scale.copy_(src.forward_operand.scale)
        if src.expert_scales is not None:
            assert dst.expert_scales is not None
            dst.expert_scales.copy_(src.expert_scales)
    else:
        raise RuntimeError(
            "E-FSDP graph requires matching expert formats across layers"
        )


def _loader(bank: ExpertWeight) -> Callable[[], ExpertWeight]:
    if isinstance(bank, NativePeerWeight):
        # Do not retain a gathered projection or its derived scales in autograd.
        return bank.for_backward()
    return lambda: bank


class ExpertStaging:
    """One unreplicated bank shared by every layer, profile and token bucket."""

    @torch.no_grad()
    def __init__(self, weights: ExpertWeights) -> None:
        self.weights = weights.map_weights(_buffer, _buffer_leaf)

    def for_layer(self, weights: ExpertWeights) -> ExpertWeights:
        """Share tensor addresses across graphs, but keep each layer's rounding sites."""

        def bind(buf: ExpertWeight, bank: ExpertWeight) -> ExpertWeight:
            if isinstance(buf, NativePeerWeight):
                assert isinstance(bank, NativePeerWeight)
                assert bank.operand_formats == buf.operand_formats
                return replace(
                    bank,
                    forward_operand=buf.forward_operand,
                    expert_scales=buf.expert_scales,
                    reload=None,
                )
            return buf

        return replace(
            self.weights,
            gate_up=bind(self.weights.gate_up, weights.gate_up),
            down=bind(self.weights.down, weights.down),
            grad_keys=weights.grad_keys,
        )

    @torch.no_grad()
    def stage(self, weights: ExpertWeights) -> Callable[[], None]:
        """Copy the current all-gather and return work for the pre-backward gather."""
        dst = self.weights
        vectors = weights.vectors()

        @torch.no_grad()
        def copy_weights(
            gate: Callable[[], ExpertWeight], down: Callable[[], ExpertWeight]
        ) -> None:
            # Reload one bank at a time to limit peak memory in backward.
            _copy_bank(dst.gate_up, gate())
            _copy_bank(dst.down, down())
            # Whole-layer checkpointing can replay the forward again in backward.
            for target, source in zip(dst.vectors(), vectors, strict=True):
                if source is not None:
                    assert target is not None
                    target.copy_(source)

        copy_weights(lambda: weights.gate_up, lambda: weights.down)
        return partial(copy_weights, _loader(weights.gate_up), _loader(weights.down))
