"""Dispatch frozen GPT-OSS experts in groups, then reduce their top-k outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2
from .expert_mix import MixExperts

if TYPE_CHECKING:
    from ...layers.expert_lora import ExpertGroups, ExpertLoRA
    from ...models.gpt_oss.experts import DenseExperts
    from ...models.gpt_oss.packed import PackedExperts
    from ...numerics import DType


def checkpointed_swiglu(
    bank: DenseExperts | PackedExperts,
    pre: Tensor,
    adapter: ExpertLoRA | None,
    gate: Tensor | None,
    up: Tensor | None,
    ends: Tensor,
    groups: ExpertGroups | None,
    dtype: DType,
) -> tuple[Tensor, Tensor | None]:
    from .recompute import checkpointed_activation

    if (bank.alpha, bank.limit) != (1.702, 7):
        raise ValueError("GPT-OSS activation replay requires alpha=1.702 and limit=7")
    if adapter is None:
        return checkpointed_activation(pre, None, None, "clipped_swiglu", dtype)
    assert gate is not None and up is not None
    return adapter.checkpointed_down(
        pre, gate, up, ends, groups, "clipped_swiglu", dtype
    )


@torch.compile(fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})
def _swiglu(
    gate_up: Tensor,
    alpha: float,
    limit: float,
    bias: Tensor | None,
    expert_ids: Tensor,
    gate_delta: Tensor | None,
    up_delta: Tensor | None,
) -> Tensor:
    # The released gate and up features are interleaved. Preserve BF16 rounding
    # at the boundaries used by the reference even when Inductor fuses the ops.
    if bias is not None:
        gate_up = gate_up + bias[expert_ids]
    gate, up = gate_up[:, ::2], gate_up[:, 1::2]
    if gate_delta is not None:
        assert up_delta is not None
        gate, up = gate + gate_delta, up + up_delta
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


@triton.jit
def _dispatch_forward(
    States: tl.tensor,
    Permutation: tl.tensor,
    Rows: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    token = tl.load(Permutation + row) // K
    h = tl.arange(0, WIDTH)
    value = tl.load(States + token * H + h, h < H, 0)
    tl.store(Rows + row * H + h, value, h < H)


@triton.jit
def _dispatch_backward(
    GradRows: tl.tensor,
    Inverse: tl.tensor,
    GradStates: tl.tensor,
    STRIDE_M: tl.tensor,
    STRIDE_H: tl.tensor,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    total = tl.full((WIDTH,), 0, tl.float32)
    for slot in tl.static_range(K):
        row = tl.load(Inverse + token * K + slot)
        total += tl.load(GradRows + row * STRIDE_M + h * STRIDE_H, h < H, 0).to(
            tl.float32
        )
    tl.store(GradStates + token * H + h, total, h < H)


class _DispatchExpertsCtx(FunctionCtx):
    top_k: int


class _DispatchExperts(Function):
    """Gather by expert. The inverse permutation gives each token exclusive ownership of dX."""

    @staticmethod
    def forward(
        ctx: _DispatchExpertsCtx,
        states: Tensor,
        permutation: Tensor,
        inverse: Tensor,
        top_k: int,
    ) -> Tensor:
        hidden = states.size(1)
        rows = states.new_empty(permutation.numel(), hidden)
        _dispatch_forward[(rows.size(0),)](
            states.contiguous(),
            permutation,
            rows,
            hidden,
            top_k,
            next_power_of_2(hidden),
        )
        ctx.save_for_backward(inverse)
        ctx.top_k = top_k
        return rows

    @staticmethod
    def backward(
        ctx: _DispatchExpertsCtx, grad: Tensor
    ) -> tuple[Tensor | None, None, None, None]:
        (inverse,) = ctx.saved_tensors
        hidden = grad.size(1)
        states = grad.new_empty(grad.size(0) // ctx.top_k, hidden)
        _dispatch_backward[(states.size(0),)](
            grad,
            inverse,
            states,
            *grad.stride(),
            hidden,
            ctx.top_k,
            next_power_of_2(hidden),
        )
        return states, None, None, None


def _run_experts(
    self: PackedExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    source_lora: Tensor | None = None,
    *,
    decode_tiles: bool,
) -> Tensor:
    states = hidden_states.reshape(-1, hidden_states.size(-1))
    # Keep the BF16 reduction order of the reference, which visits experts by ID.
    ordered, choices = router_indices.sort(dim=1)
    expert_ids, permutation = ordered.flatten().sort()
    ends = torch.searchsorted(
        expert_ids, torch.arange(1, self.num_experts + 1, device=states.device)
    ).int()
    inverse = torch.empty_like(permutation)
    inverse.scatter_(
        0, permutation, torch.arange(permutation.numel(), device=states.device)
    )
    rows = _DispatchExperts.apply(states, permutation, inverse, ordered.size(1))
    adapter = getattr(self, "expert_lora", None)
    gate_delta = up_delta = groups = None
    if adapter is not None:
        token_ids = permutation // ordered.size(1)
        adapter, groups = adapter.route_rows(token_ids, ends)
        gate_delta, up_delta = adapter.gate_up(
            states, token_ids, ends, groups, source_lora
        )
    if decode_tiles:
        from .mxfp4_grouped import grouped_projection

        gate_up = grouped_projection(
            rows,
            ends,
            self.gate_up_proj_blocks,
            self.gate_up_proj_scales,
            self.gate_up_proj_bias,
        )
        gate_bias = down_bias = None
    else:
        from .mxfp4_reference import reference_projection

        gate_up = reference_projection(
            rows, ends, self.gate_up_proj_blocks, self.gate_up_proj_scales
        )
        gate_bias, down_bias = self.gate_up_proj_bias, self.down_proj_bias
    save = getattr(self, "save_preactivation", None)
    down_delta = None
    if save is not None:
        if gate_bias is not None:
            gate_up = gate_up + gate_bias.index_select(0, expert_ids)
        activated, down_delta = checkpointed_swiglu(
            self, gate_up, adapter, gate_delta, up_delta, ends, groups, save
        )
    else:
        activated = _swiglu(
            gate_up, self.alpha, self.limit, gate_bias, expert_ids, gate_delta, up_delta
        )
    if decode_tiles:
        projected = grouped_projection(
            activated,
            ends,
            self.down_proj_blocks,
            self.down_proj_scales,
            self.down_proj_bias,
        )
    else:
        projected = reference_projection(
            activated, ends, self.down_proj_blocks, self.down_proj_scales
        )
    if adapter is not None:
        if down_bias is not None:
            projected = projected + down_bias.index_select(0, expert_ids)
            down_bias = None
        if down_delta is None:
            down_delta = adapter.down(activated, ends, groups)
        projected = projected + down_delta
    weights = routing_weights.gather(1, choices)
    return MixExperts.apply(
        projected, weights, permutation, inverse, down_bias, ordered
    ).view_as(hidden_states)


def fused_forward(
    self: PackedExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    source_lora: Tensor | None = None,
) -> Tensor:
    return _run_experts(
        self,
        hidden_states,
        router_indices,
        routing_weights,
        source_lora,
        decode_tiles=False,
    )


def tile_fused_forward(
    self: PackedExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    source_lora: Tensor | None = None,
) -> Tensor:
    return _run_experts(
        self,
        hidden_states,
        router_indices,
        routing_weights,
        source_lora,
        decode_tiles=True,
    )
