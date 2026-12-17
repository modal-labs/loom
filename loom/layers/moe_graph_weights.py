"""Keep CUDA graph addresses stable across weight reloads and E-FSDP all-gathers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..kernels.moe.blockscaled import NativeFP4Weight, NativeMXFP8Weight, _NativeWeight
from ..kernels.moe.mxfp8_training import MXFP8TrainingWeight
from ..kernels.moe.torch_mlp import ReloadableWeight

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

    from ..kernels.moe.cute_mlp import ExpertBank


def _master(w: ExpertBank | None) -> Tensor | None:
    return w if isinstance(w, Tensor) else getattr(w, "master", None)


def _same_operand(a: ExpertBank, b: ExpertBank) -> bool:
    if a is b:
        return True
    a_tensor, b_tensor = _master(a), _master(b)
    if a_tensor is not None and b_tensor is not None:
        # A transposed parameter can be a fresh view on each forward.
        return (
            type(a) is type(b)
            and a_tensor.dtype == b_tensor.dtype
            and a_tensor.is_set_to(b_tensor)
        )
    if isinstance(a, ReloadableWeight) and isinstance(b, ReloadableWeight):
        # A decoder can also bind a fresh loader to the same frozen bank.
        left, right = a.dequantize, b.dequantize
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

    gate_up: ExpertBank
    down: ExpertBank
    gate_up_bias: Tensor | None
    down_bias: Tensor | None

    def parameters(self) -> tuple[Tensor, ...]:
        return tuple(
            p
            for operand in (self.gate_up, self.down, self.gate_up_bias, self.down_bias)
            if (p := _master(operand)) is not None and p.requires_grad
        )

    def for_capture(self) -> ExpertWeights:
        # Preserve storage, but do not reuse the AccumulateGrad nodes created
        # on the training stream during discovery.
        def leaf(t: Tensor) -> Tensor:
            return t.detach().requires_grad_(t.requires_grad)

        def operand(w: ExpertBank) -> ExpertBank:
            if isinstance(w, MXFP8TrainingWeight):
                return MXFP8TrainingWeight(leaf(w.master), grad_rng=w.grad_rng)
            return leaf(w) if isinstance(w, Tensor) else w

        return ExpertWeights(
            operand(self.gate_up),
            operand(self.down),
            leaf(self.gate_up_bias) if self.gate_up_bias is not None else None,
            leaf(self.down_bias) if self.down_bias is not None else None,
        )

    def matches(self, other: ExpertWeights) -> bool:
        # Base experts must keep the addresses used during capture.
        return (
            _same_operand(self.gate_up, other.gate_up)
            and _same_operand(self.down, other.down)
            and self.gate_up_bias is other.gate_up_bias
            and self.down_bias is other.down_bias
        )


def _leaf(p: Tensor) -> Tensor:
    return p.detach().clone().requires_grad_(p.requires_grad)


def _operand(op: BlockScaledOperand) -> BlockScaledOperand:
    return replace(op, qdata=op.qdata.clone(), scale=op.scale.clone())


def _buffer(bank: ExpertBank) -> ExpertBank:
    if isinstance(bank, Tensor):
        return _leaf(bank)
    if isinstance(bank, MXFP8TrainingWeight):
        return MXFP8TrainingWeight(_leaf(bank.master), grad_rng=bank.grad_rng)
    if isinstance(bank, ReloadableWeight):
        return _leaf(bank.dequantize())
    if isinstance(bank, _NativeWeight):
        # Sharded MXFP8 only builds the adjoint on a backward gather.
        if isinstance(bank, NativeMXFP8Weight) and bank.cached_adjoint is None:
            bank = bank.for_backward()()
        adjoint, scales = bank.cached_adjoint, bank.expert_scales
        return replace(
            bank,
            forward_operand=_operand(bank.forward_operand),
            cached_adjoint=_operand(adjoint) if adjoint is not None else None,
            expert_scales=scales.clone() if scales is not None else None,
            reload=None,
        )
    raise TypeError(f"Unsupported E-FSDP graph bank {type(bank).__name__}")


def _copy_bank(dst: ExpertBank, src: ExpertBank, *, sharded: bool) -> None:
    if isinstance(src, ReloadableWeight):
        src = src.dequantize()
    if isinstance(dst, Tensor) and isinstance(src, Tensor):
        dst.copy_(src)
    elif isinstance(dst, MXFP8TrainingWeight) and isinstance(src, MXFP8TrainingWeight):
        dst.master.copy_(src.master)
    elif (
        isinstance(dst, _NativeWeight)
        and isinstance(src, _NativeWeight)
        and type(src) is type(dst)
    ):
        if sharded:
            dst.forward_operand.qdata.copy_(src.forward_operand.qdata)
            if src.expert_scales is not None:
                assert dst.expert_scales is not None
                dst.expert_scales.copy_(src.expert_scales)
        elif (
            not dst.forward_operand.qdata.is_set_to(src.forward_operand.qdata)
            or dst.expert_scales is not src.expert_scales
        ):
            raise RuntimeError("Resident FP4 storage changed after graph capture")
        dst.forward_operand.scale.copy_(src.forward_operand.scale)
        if src.cached_adjoint is not None:
            assert dst.cached_adjoint is not None
            dst.cached_adjoint.qdata.copy_(src.cached_adjoint.qdata)
            dst.cached_adjoint.scale.copy_(src.cached_adjoint.scale)
    else:
        raise RuntimeError(
            "E-FSDP graph requires matching expert formats across layers"
        )


def _loader(bank: ExpertBank) -> Callable[[], ExpertBank]:
    if isinstance(bank, _NativeWeight):
        # Do not retain a gathered projection or its derived scales in autograd.
        return bank.for_backward()
    return lambda: bank


class ExpertStaging:
    """Share only the buffers whose addresses can change between graph replays."""

    @torch.no_grad()
    def __init__(self, weights: ExpertWeights, *, sharded: bool) -> None:
        self.sharded = sharded
        if not sharded:
            # The first layer's freshly packed scales can serve as scratch.
            self.weights = weights
            return
        gate, down = weights.gate_up_bias, weights.down_bias
        self.weights = replace(
            weights,
            gate_up=_buffer(weights.gate_up),
            down=_buffer(weights.down),
            gate_up_bias=_leaf(gate) if gate is not None else None,
            down_bias=_leaf(down) if down is not None else None,
        )

    def bind(self, weights: ExpertWeights) -> ExpertWeights:
        if self.sharded:
            return self.weights

        # Resident FP4 codes and per-expert scales already have stable addresses.
        # Only the interleaved block scales are rebuilt on each invocation.
        def bind(bank: ExpertBank, scratch: ExpertBank) -> NativeFP4Weight:
            assert isinstance(bank, NativeFP4Weight) and isinstance(
                scratch, NativeFP4Weight
            )
            op = replace(bank.forward_operand, scale=scratch.forward_operand.scale)
            return replace(bank, forward_operand=op, reload=None)

        return replace(
            weights,
            gate_up=bind(weights.gate_up, self.weights.gate_up),
            down=bind(weights.down, self.weights.down),
        )

    @torch.no_grad()
    def stage(
        self, dst: ExpertWeights, weights: ExpertWeights
    ) -> Callable[[bool], None]:
        """Populate the captured buffers and prepare to restore them in backward."""
        gate_bias, down_bias = weights.gate_up_bias, weights.down_bias

        def copy_biases() -> None:
            # Whole-layer checkpointing can replay the forward again in backward.
            if gate_bias is not None:
                assert dst.gate_up_bias is not None
                dst.gate_up_bias.copy_(gate_bias)
            if down_bias is not None:
                assert dst.down_bias is not None
                dst.down_bias.copy_(down_bias)

        _copy_bank(dst.gate_up, weights.gate_up, sharded=self.sharded)
        _copy_bank(dst.down, weights.down, sharded=self.sharded)
        copy_biases()
        gate, down = _loader(weights.gate_up), _loader(weights.down)

        @torch.no_grad()
        def refresh(tape_restored: bool) -> None:
            # Replay also restored this layer's block scales. Sharded weights
            # can still require a backward-only operand from the new gather.
            if tape_restored and not self.sharded:
                return
            _copy_bank(dst.gate_up, gate(), sharded=self.sharded)
            _copy_bank(dst.down, down(), sharded=self.sharded)
            copy_biases()

        return refresh
