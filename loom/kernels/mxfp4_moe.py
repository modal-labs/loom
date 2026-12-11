"""Dispatch frozen GPT-OSS experts in groups, then reduce their top-k outputs."""

import torch
import triton
import triton.language as tl


@torch.compile(fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})
def _swiglu(gate_up, alpha, limit, bias, expert_ids, gate_delta, up_delta):
    # The released gate and up features are interleaved. Preserve BF16 rounding
    # at the boundaries used by the reference even when Inductor fuses the ops.
    if bias is not None:
        gate_up = gate_up + bias[expert_ids]
    gate, up = gate_up[:, ::2], gate_up[:, 1::2]
    if gate_delta is not None:
        gate, up = gate + gate_delta, up + up_delta
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


@triton.jit
def _dispatch_forward(
    States, Permutation, Rows, H: tl.constexpr, K: tl.constexpr, WIDTH: tl.constexpr
):
    row = tl.program_id(0)
    token = tl.load(Permutation + row) // K
    h = tl.arange(0, WIDTH)
    value = tl.load(States + token * H + h, h < H, 0)
    tl.store(Rows + row * H + h, value, h < H)


@triton.jit
def _dispatch_backward(
    GradRows,
    Inverse,
    GradStates,
    STRIDE_M,
    STRIDE_H,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    total = tl.full((WIDTH,), 0, tl.float32)
    for slot in tl.static_range(K):
        row = tl.load(Inverse + token * K + slot)
        total += tl.load(GradRows + row * STRIDE_M + h * STRIDE_H, h < H, 0).to(
            tl.float32
        )
    tl.store(GradStates + token * H + h, total, h < H)


class _DispatchExperts(torch.autograd.Function):
    """Gather by expert. The inverse permutation gives each token exclusive ownership of dX."""

    @staticmethod
    def forward(ctx, states, permutation, inverse, top_k):
        hidden = states.size(1)
        rows = states.new_empty(permutation.numel(), hidden)
        _dispatch_forward[(rows.size(0),)](
            states.contiguous(),
            permutation,
            rows,
            hidden,
            top_k,
            triton.next_power_of_2(hidden),
        )
        ctx.save_for_backward(inverse)
        ctx.top_k = top_k
        return rows

    @staticmethod
    def backward(ctx, grad):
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
            triton.next_power_of_2(hidden),
        )
        return states, None, None, None


@triton.jit
def _mix_forward(
    Values,
    Weights,
    Inverse,
    Bias,
    Experts,
    Out,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    combined = tl.full((WIDTH,), 0, tl.float32)
    for slot in tl.static_range(K):
        offset = token * K + slot
        row = tl.load(Inverse + offset)
        value = tl.load(Values + row * H + h, h < H, 0).to(tl.float32)
        if HAS_BIAS:
            expert = tl.load(Experts + offset)
            bias = tl.load(Bias + expert * H + h, h < H, 0).to(tl.float32)
            value = (value + bias).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(Weights + offset).to(tl.float32)
        term = (weight * value).to(tl.bfloat16).to(tl.float32)
        combined = (combined + term).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + token * H + h, combined, h < H)


@triton.jit
def _mix_backward(
    Grad,
    Values,
    Weights,
    Permutation,
    Bias,
    Experts,
    DValues,
    DWeights,
    GRAD_ROW_STRIDE,
    GRAD_COL_STRIDE,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    slot = tl.load(Permutation + row)
    token = slot // K
    dy = tl.load(Grad + token * GRAD_ROW_STRIDE + h * GRAD_COL_STRIDE, h < H, 0).to(
        tl.float32
    )
    value = tl.load(Values + row * H + h, h < H, 0).to(tl.float32)
    if HAS_BIAS:
        expert = tl.load(Experts + slot)
        bias = tl.load(Bias + expert * H + h, h < H, 0).to(tl.float32)
        value = (value + bias).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(Weights + slot).to(tl.float32)
    tl.store(DValues + row * H + h, dy * weight, h < H)
    dot = tl.sum((dy * value).to(tl.bfloat16).to(tl.float32), axis=0)
    tl.store(DWeights + slot, dot)


class _MixExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, permutation, inverse, bias, experts):
        tokens, top_k = weights.shape
        hidden = values.size(1)
        out = values.new_empty(tokens, hidden)
        _mix_forward[(tokens,)](
            values,
            weights,
            inverse,
            bias,
            experts,
            out,
            hidden,
            top_k,
            WIDTH=triton.next_power_of_2(hidden),
            HAS_BIAS=bias is not None,
        )
        ctx.save_for_backward(values, weights, permutation, bias, experts)
        return out

    @staticmethod
    def backward(ctx, grad):
        values, weights, permutation, bias, experts = ctx.saved_tensors
        rows, hidden = values.shape
        dvalues = torch.empty_like(values)
        dweights = torch.empty_like(weights)
        _mix_backward[(rows,)](
            grad,
            values,
            weights,
            permutation,
            bias,
            experts,
            dvalues,
            dweights,
            *grad.stride(),
            hidden,
            weights.size(1),
            WIDTH=triton.next_power_of_2(hidden),
            HAS_BIAS=bias is not None,
        )
        return dvalues, dweights, None, None, None, None


def _run_experts(self, hidden_states, router_indices, routing_weights, *, decode_tiles):
    states = hidden_states.reshape(-1, hidden_states.size(-1))
    # Keep the BF16 reduction order of the reference, which visits experts by ID.
    ordered = router_indices.sort(dim=1).values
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
    gate_delta = up_delta = None
    if adapter is not None:
        gate_delta, up_delta = adapter.gate_up(
            states, permutation // ordered.size(1), ends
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
        activated = _swiglu(
            gate_up, self.alpha, self.limit, None, expert_ids, gate_delta, up_delta
        )
        projected = grouped_projection(
            activated,
            ends,
            self.down_proj_blocks,
            self.down_proj_scales,
            self.down_proj_bias,
        )
        down_bias = None
    else:
        from .mxfp4_reference import reference_projection

        gate_up = reference_projection(
            rows, ends, self.gate_up_proj_blocks, self.gate_up_proj_scales
        )
        activated = _swiglu(
            gate_up,
            self.alpha,
            self.limit,
            self.gate_up_proj_bias,
            expert_ids,
            gate_delta,
            up_delta,
        )
        projected = reference_projection(
            activated, ends, self.down_proj_blocks, self.down_proj_scales
        )
        down_bias = self.down_proj_bias
    if adapter is not None:
        if down_bias is not None:
            projected = projected + down_bias.index_select(0, expert_ids)
            down_bias = None
        projected = projected + adapter.down(activated, ends)
    weights = routing_weights.gather(1, ordered)
    return _MixExperts.apply(
        projected, weights, permutation, inverse, down_bias, ordered
    ).view_as(hidden_states)


def fused_forward(self, hidden_states, router_indices, routing_weights):
    return _run_experts(
        self, hidden_states, router_indices, routing_weights, decode_tiles=False
    )


def tile_fused_forward(self, hidden_states, router_indices, routing_weights):
    return _run_experts(
        self, hidden_states, router_indices, routing_weights, decode_tiles=True
    )
