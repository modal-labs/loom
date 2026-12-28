"""Grouped projections for local and peer-routed experts."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...layers.moe_config import MoEActivation
from ...numerics import DType
from ..autograd import Function, FunctionCtx
from ..lora import lora_linear
from ..triton_utils import next_power_of_2
from .lora import (
    expert_factors,
    pad_shared,
    source_weight,
    validate_factors,
)
from .routing.rows import ExpertOutputNorm, ExpertRoutes
from .torch_mlp import empty_expert_output, is_dense_weight, split_weight
from .weights.blockscaled import NativePeerWeight
from .weights.mxfp8_training import MXFP8ProjectionState

if TYPE_CHECKING:
    from quack.gemm_config import GemmConfig

    from .torch_mlp import DecodableWeight
    from .weights.mxfp8_training import MXFP8GradKeys

    ExpertWeight = Tensor | DecodableWeight | NativePeerWeight


@lru_cache(maxsize=32)
def _config(device: torch.device, tile_n: int = 128) -> GemmConfig:
    from quack.gemm_config import default_config

    return replace(
        default_config(device), tile_m=128, tile_n=tile_n, cluster_m=1, cluster_n=1
    )


def _values(bank: Tensor | DecodableWeight) -> Tensor:
    # Keep only resident low-precision weights between forward and backward.
    return bank if is_dense_weight(bank) else bank.dequantize()


def _project(
    x: Tensor,
    weights: Tensor,
    cu: Tensor,
    config: GemmConfig | None,
    residual: Tensor | None = None,
) -> Tensor:
    from quack.gemm_interface import gemm_tuned

    # LoRA update path
    if residual is not None:
        from ..quack import bf16_residual

        return bf16_residual(
            x, weights, residual, cu_seqlens_m=cu, config=config, tuned=False
        )["D"]
    out = x.new_empty((x.size(0), weights.size(-1)))
    gemm_tuned.fn(x, weights, out, cu_seqlens_m=cu, config=config)
    return out


class _ExpertProjectionCtx(FunctionCtx[Tensor | None, Tensor | None, Tensor]):
    packed: DecodableWeight | None
    config: GemmConfig | None
    residual: bool


class _ExpertProjection(Function):
    """Grouped BF16 expert projection with input and optional base-weight gradients."""

    @staticmethod
    def forward(
        ctx: _ExpertProjectionCtx,
        rows: Tensor,
        bank: Tensor | DecodableWeight,
        cu: Tensor,
        config: GemmConfig | None,
        residual: Tensor | None,
    ) -> Tensor:
        saved_weight, ctx.packed = split_weight(bank)
        ctx.config = config
        ctx.residual = residual is not None
        ctx.save_for_backward(
            rows if ctx.needs_input_grad[1] else None,
            saved_weight,
            cu,
        )
        return _project(rows, _values(bank).mT, cu, config, residual)

    @staticmethod
    def backward(ctx: _ExpertProjectionCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        from ..quack import gemm

        rows, bank, cu = ctx.saved_tensors
        if bank is None:
            bank = ctx.packed
        assert bank is not None
        grad = grad.contiguous()
        dx = (
            _project(grad, _values(bank), cu, ctx.config)
            if ctx.needs_input_grad[0]
            else None
        )
        dw = (
            gemm(grad.T, rows, cu_seqlens_k=cu, tuned=False)
            if rows is not None
            else None
        )
        return dx, dw, None, None, grad if ctx.residual else None


def _project_bank(
    x: Tensor,
    bank: ExpertWeight,
    cu: Tensor,
    config: GemmConfig | None = None,
) -> Tensor:
    if isinstance(bank, NativePeerWeight):
        return bank.project(x, cu)
    return _ExpertProjection.apply(x, bank, cu, config, None)


@triton.jit
def _bias_add(
    X: tl.tensor,
    Bias: tl.tensor,
    Ids: tl.tensor,
    Out: tl.tensor,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    tiles = tl.cdiv(WIDTH, TILE)
    row = pid // tiles
    expert = tl.load(Ids + row).to(tl.int64)
    h = (pid % tiles) * TILE + tl.arange(0, TILE)
    # A packed gate/up projection can exceed 2**31 elements.
    offset = row.to(tl.int64) * WIDTH + h
    x = tl.load(X + offset, h < WIDTH, 0)
    bias = tl.load(Bias + expert * WIDTH + h, h < WIDTH, 0)
    tl.store(Out + offset, x.to(tl.float32) + bias.to(tl.float32), h < WIDTH)


@triton.jit
def _bias_grad(
    Grad: tl.tensor,
    Cu: tl.tensor,
    Partial: tl.tensor,
    S0: tl.constexpr,
    S1: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
) -> None:
    block, split, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Cu + expert)
    end = tl.load(Cu + expert + 1)
    col = block * COLS + tl.arange(0, COLS)
    acc = tl.full((ROWS, COLS), 0.0, tl.float32)
    for i in tl.range(start + split * ROWS, end, tl.num_programs(1) * ROWS):
        row = i + tl.arange(0, ROWS)
        offset = row[:, None].to(tl.int64) * S0 + col[None, :] * S1
        mask = (row[:, None] < end) & (col[None, :] < WIDTH)
        acc += tl.load(Grad + offset, mask, 0).to(tl.float32)
    pos = (split * tl.num_programs(2) + expert) * WIDTH + col
    tl.store(Partial + pos, tl.sum(acc, 0), col < WIDTH)


def expert_bias_grad(grad: Tensor, cu: Tensor) -> Tensor:
    """Reduce contiguous expert runs in FP32, including empty and skewed runs."""
    width = grad.size(1)
    experts = cu.numel() - 1
    # Keep the reduction tree independent of the graph's padded row count.
    splits = min(32, triton.cdiv(1024, experts * triton.cdiv(width, 128)))
    partial = torch.empty(
        (splits, experts, width), device=grad.device, dtype=torch.float32
    )
    with torch.cuda.device(grad.device):
        _bias_grad[(triton.cdiv(width, 128), splits, experts)](
            grad, cu, partial, *grad.stride(), width, 64, 128
        )
    return partial.sum(0).to(grad.dtype)


def weight_grads(
    grad: Tensor, rows: Tensor | None, cu: Tensor, bias_grad: bool
) -> tuple[Tensor | None, Tensor | None]:
    """Compute the requested BF16 expert weight and bias gradients in row order."""
    dw = F.grouped_mm(grad.T, rows, offs=cu[1:]) if rows is not None else None
    return dw, expert_bias_grad(grad, cu) if bias_grad else None


class _ExpertBias(Function):
    """Broadcast one BF16 bias per expert without materializing routed copies."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, x: Tensor, bias: Tensor, ids: Tensor, cu: Tensor
    ) -> Tensor:
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(cu)
        rows, width = x.shape
        tile = min(2048, next_power_of_2(width))
        out = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _bias_add[(rows * triton.cdiv(width, tile),)](
                x, bias, ids, out, width, tile
            )
        return out

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor, Tensor | None, None, None]:
        db = (
            expert_bias_grad(grad, ctx.saved_tensors[0])
            if ctx.needs_input_grad[1]
            else None
        )
        return grad, db, None, None


def _add_expert_bias(x: Tensor, bias: Tensor, ids: Tensor, cu: Tensor) -> Tensor:
    return _ExpertBias.apply(x.contiguous(), bias.to(x.dtype).contiguous(), ids, cu)


def routed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    routes: ExpertRoutes | None = None,
    mxfp8_grad_keys: MXFP8GradKeys | None = None,
    adapter_ends: Tensor | None = None,
    lora: tuple[Tensor, ...] | None = None,
    shared_reduced: Tensor | None = None,
    save_preactivation: DType | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    output_norm: ExpertOutputNorm | None = None,
) -> Tensor:
    """Run the expert MLP on BF16 rows, optionally dispatching and combining them.

    ends contains exclusive row ends in expert order. It must be int32,
    nondecreasing, and end at M. Repeated ends denote empty experts. gate_up
    is [E,2I,H] with interleaved gate/up rows, or [E,I,H] for squared
    ReLU. Down is [E,H,I]. Trainable MXFP8 accepts either dense weights or
    packed 32x32 tiles. Without routes, inputs and outputs are in expert order.
    With routes, the input and output are in token order. Gate/up gathers
    source rows and the down projection combines results in top-k order.

    Gated experts support standard, clipped, clamped, and softcapped SwiGLU.
    Squared ReLU omits both gate factors and uses a single up projection.
    Optional per-expert gate_up_bias [E,2I] and down_bias [E,H] are added
    before their BF16 LoRA residuals. Optional output normalization follows
    the down residual, before the weighted sum.

    lora contains gate_A [r,H], gate_B [E,I,r], up_A [r,H], up_B [E,I,r],
    down_A [E,r,I], and down_B [H,r], in that order. FP32 master tensors
    compute in BF16. shared_reduced optionally supplies the A projections
    computed before dispatch, shaped [M,2r] for SwiGLU or [M,r] for squared
    ReLU. For stacked factors, adapter_ends gives the cumulative row count
    for each (expert, adapter) group. Base projections still use ends.
    """
    from .down import project_down
    from .gate_up import ExpertLoRA, project_gate_up

    activation = MoEActivation(activation)
    gated = activation.gated
    if rows.ndim != 2 or rows.dtype != torch.bfloat16 or not rows.is_cuda:
        raise ValueError("routed_mlp requires a 2D CUDA BF16 input")
    peer = routes.peer if routes is not None else None
    peer_projection = peer is not None and mxfp8_grad_keys is None
    if not peer_projection and torch.cuda.get_device_capability(rows.device)[0] != 10:
        raise ValueError("routed_mlp requires a Blackwell SM100/SM103 GPU")
    replicas = peer.replicas if peer is not None else None
    count, width, hidden = gate_up.shape
    experts = 2 * count if replicas is not None else count
    intermediate = width // 2 if gated else width
    if (
        (gated and width % 2)
        or rows.size(1) != hidden
        or tuple(down.shape) != (count, hidden, intermediate)
        or ends.dtype != torch.int32
        or ends.shape != (experts,)
        or ends.device != rows.device
    ):
        raise ValueError("incompatible expert projection shapes or cumulative ends")
    for weight in (gate_up, down):
        if weight.device != rows.device or (
            mxfp8_grad_keys is None
            and isinstance(weight, Tensor)
            and weight.dtype != rows.dtype
        ):
            raise ValueError("expert banks must be BF16 or packed, on the input device")
    for bias, channels in ((gate_up_bias, width), (down_bias, hidden)):
        if bias is None:
            continue
        if (
            bias.shape != (experts, channels)
            or bias.device != rows.device
            or not bias.is_floating_point()
        ):
            raise ValueError(
                "expert biases must be floating [experts, output_channels] on the input device"
            )
        if peer_projection and (
            bias.dtype != torch.bfloat16
            or not bias.is_contiguous()
            or (isinstance(gate_up, NativePeerWeight) and bias.requires_grad)
        ):
            raise ValueError(
                "peer projections require contiguous BF16 biases, frozen for packed banks"
            )
    mx_gate = mx_down = None
    if mxfp8_grad_keys is not None:
        if (
            lora is not None
            or not isinstance(gate_up, Tensor)
            or not isinstance(down, Tensor)
        ):
            raise ValueError("MXFP8 training requires two tensor weights without LoRA")
        gate_key, down_key = mxfp8_grad_keys
        mx_gate = MXFP8ProjectionState(gate_up, gate_key, replicas)
        mx_down = MXFP8ProjectionState(down, down_key, replicas)
    elif isinstance(gate_up, NativePeerWeight) or isinstance(down, NativePeerWeight):
        if not (
            isinstance(gate_up, NativePeerWeight)
            and isinstance(down, NativePeerWeight)
            and gate_up.weight_format == down.weight_format
        ):
            raise ValueError(
                "both expert banks must use the same native block-scaled path"
            )
    if shared_reduced is not None and lora is None:
        raise ValueError("shared_reduced requires LoRA factors")
    if lora is not None and peer is None:
        rank = validate_factors(
            lora, down.shape, rows.device, gated=gated, stacked=adapter_ends is not None
        )
        routed_rows = rows.size(0) if routes is None else routes.source.numel()
        if shared_reduced is not None and (
            shared_reduced.shape != (routed_rows, 2 * rank if gated else rank)
            or shared_reduced.device != rows.device
            or shared_reduced.dtype != rows.dtype
        ):
            raise ValueError(
                "shared_reduced must match the routed rows and source projections"
            )

    if not rows.size(0):
        return empty_expert_output(
            rows,
            gate_up,
            down,
            gate_up_bias,
            down_bias,
            *(lora or ()),
            shared_reduced,
            routes.scores if routes is not None else None,
        )

    cu = F.pad(ends, (1, 0))
    tile_n = (
        256 if save_preactivation and hidden % 256 == intermediate % 256 == 0 else 128
    )
    config = (
        None
        if peer or mx_gate or isinstance(gate_up, NativePeerWeight)
        else _config(rows.device, tile_n)
    )
    lora_cu = cu if adapter_ends is None else F.pad(adapter_ends, (1, 0))
    adapter = None
    if lora is not None:
        if shared_reduced is None:
            if routes is not None or adapter_ends is not None:
                raise ValueError("local gate dispatch requires routed LoRA features")
            shared_reduced = lora_linear(rows, source_weight(lora).to(rows.dtype))
        if peer is None:
            padding = -rank % 8
            shared_reduced = pad_shared(shared_reduced, padding, gated=gated)
        else:
            # Shared A was padded on the projection stream while peers published routes.
            padding = peer.rank - lora[0].size(-2)
        adapter = ExpertLoRA(
            shared_reduced, lora_cu, *expert_factors(lora, padding, rows.dtype)
        )

    expert_ids = None
    if (not peer_projection or output_norm is not None) and (
        gate_up_bias is not None or down_bias is not None
    ):
        n = rows.size(0) if routes is None else routes.source.numel()
        expert_ids = torch.searchsorted(
            cu[1:], torch.arange(n, device=rows.device, dtype=cu.dtype), right=True
        )
    gate = project_gate_up(
        rows,
        gate_up,
        cu,
        routes,
        activation,
        save_preactivation,
        lora=adapter,
        mx=mx_gate,
        bias=gate_up_bias,
        down_scales=down.expert_scales
        if peer_projection and isinstance(down, NativePeerWeight)
        else None,
        config=config,
        expert_ids=expert_ids,
    )

    return project_down(
        gate,
        down,
        cu,
        routes,
        activation,
        save_preactivation,
        lora=adapter,
        mx=mx_down,
        bias=down_bias,
        output_norm=output_norm,
        config=config,
        expert_ids=expert_ids,
    )
