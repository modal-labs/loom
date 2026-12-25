"""Rank-local Blackwell MoE with expert-sorted input and output rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from ...layers.moe_config import MoEActivation
from ...numerics import DType
from ..autograd import Function, FunctionCtx
from ..grouped_linear import FactorProjection
from ..lora import lora_linear
from ..triton_utils import next_power_of_2
from .capture import project_down_lora
from .lora import (
    expert_factors,
    gate_deltas,
    pad_shared,
    source_weight,
    validate_factors,
)
from .recompute import expert_activation, project_down
from .torch_mlp import (
    empty_expert_output,
    is_dense_weight,
    is_native_weight,
    split_weight,
)
from .weights.blockscaled import NativePeerWeight
from .weights.mxfp8_training import MXFP8TrainingWeight

if TYPE_CHECKING:
    from quack.gemm_config import GemmConfig

    from .torch_mlp import DecodableWeight

    ExpertWeight = Tensor | DecodableWeight | NativePeerWeight | MXFP8TrainingWeight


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
    if is_native_weight(bank):
        return bank.project(x, cu)
    return _ExpertProjection.apply(x, bank, cu, config, None)


class _GatherGateCtx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]):
    config: GemmConfig | None
    top_k: int


class _GatherGate(Function):
    """Retain source tokens and rebuild the expert rows for trainable gates."""

    @staticmethod
    def forward(
        ctx: _GatherGateCtx,
        rows: Tensor,
        bank: Tensor,
        cu: Tensor,
        routes: tuple[Tensor, Tensor, int],
        config: GemmConfig | None,
    ) -> Tensor:
        from ..quack import gemm

        order, inverse, ctx.top_k = routes
        ctx.config = config
        tokens = order // ctx.top_k
        if ctx.needs_input_grad[1]:
            # Keep the same forward GEMM as explicit dispatch. Only dW needs
            # the expanded input, which we can gather again from the source.
            ctx.save_for_backward(bank, cu, inverse, rows, tokens)
            return _project(rows.index_select(0, tokens), bank.mT, cu, config)
        ctx.save_for_backward(bank, cu, inverse, None, None)
        return gemm(rows, bank.mT, cu_seqlens_m=cu, A_idx=tokens.int(), tuned=False)

    @staticmethod
    def backward(
        ctx: _GatherGateCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        from ..quack import gemm
        from .routing.gather import gather_sum

        bank, cu, inverse, rows, tokens = ctx.saved_tensors
        grad = grad.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = gather_sum(_project(grad, bank, cu, ctx.config), inverse, ctx.top_k)
        if rows is not None:
            assert tokens is not None
            dw = gemm(
                grad.T, rows.index_select(0, tokens), cu_seqlens_k=cu, tuned=False
            )
        return dx, dw, None, None, None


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
    local_routes: tuple[Tensor, Tensor, int] | None = None,
    combine: Callable[[Tensor], Tensor] | None = None,
    lora: tuple[Tensor, ...] | None = None,
    shared_reduced: Tensor | None = None,
    save_preactivation: DType | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
) -> Tensor:
    """Apply one MoE layer's local experts to sorted BF16 rows on Blackwell.

    ends contains exclusive row ends in expert order. It must be int32,
    nondecreasing, and end at M. Repeated ends denote empty experts. gate_up
    is [E,2I,H] with interleaved gate/up rows, or [E,I,H] for clamped squared
    ReLU. Down is [E,H,I]. Each bank is a BF16 tensor (trainable or
    frozen), a frozen packed weight, or a prepared native block-scaled
    bank. The caller owns routing and combine.
    With local_routes=(order, inverse, top_k), rows are unexpanded source
    tokens. Frozen gates gather directly from source tokens. Trainable gates
    can re-create the routed rows in backward. Pass combine to checkpoint
    the down projection together with the local reduction.

    Gated experts support standard, clipped, clamped, and softcapped SwiGLU.
    Clamped squared ReLU omits both gate factors and uses a single up projection.
    Optional per-expert gate_up_bias [E,2I] and down_bias [E,H] are added
    before their BF16 LoRA residuals.

    lora contains gate_A [r,H], gate_B [E,I,r], up_A [r,H], up_B [E,I,r],
    down_A [E,r,I], and down_B [H,r], in that order. FP32 master tensors
    compute in BF16. shared_reduced optionally supplies the A projections
    computed before dispatch, shaped [M,2r] for SwiGLU or [M,r] for squared
    ReLU. Gradients flow back through it to the source inputs and shared factors.
    """
    gated = MoEActivation(activation).gated
    activation = MoEActivation(activation).value
    if rows.ndim != 2 or rows.dtype != torch.bfloat16 or not rows.is_cuda:
        raise ValueError("routed_mlp requires a 2D CUDA BF16 input")
    if torch.cuda.get_device_capability(rows.device)[0] != 10:
        raise ValueError("routed_mlp requires a Blackwell SM100/SM103 GPU")
    experts, width, hidden = gate_up.shape
    intermediate = width // 2 if gated else width
    if (
        (gated and width % 2)
        or rows.size(1) != hidden
        or tuple(down.shape) != (experts, hidden, intermediate)
        or ends.dtype != torch.int32
        or ends.shape != (experts,)
        or ends.device != rows.device
    ):
        raise ValueError("incompatible expert projection shapes or cumulative ends")
    for weight in (gate_up, down):
        if weight.device != rows.device or (
            isinstance(weight, torch.Tensor) and weight.dtype != rows.dtype
        ):
            raise ValueError("expert banks must be BF16 or packed, on the input device")
    for bias, channels in ((gate_up_bias, width), (down_bias, hidden)):
        if bias is not None and (
            bias.shape != (experts, channels)
            or bias.device != rows.device
            or not bias.is_floating_point()
        ):
            raise ValueError(
                "expert biases must be floating [experts, output_channels] on the input device"
            )
    native = is_native_weight(gate_up)
    if (
        native != is_native_weight(down)
        or (native and type(gate_up) is not type(down))
        or (
            isinstance(gate_up, NativePeerWeight)
            and isinstance(down, NativePeerWeight)
            and gate_up.weight_format != down.weight_format
        )
    ):
        raise ValueError("both expert banks must use the same native block-scaled path")
    if shared_reduced is not None and lora is None:
        raise ValueError("shared_reduced requires LoRA factors")
    if lora is not None:
        rank = validate_factors(lora, down.shape, rows.device, gated=gated)
        routed_rows = rows.size(0) if local_routes is None else local_routes[0].numel()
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
            rows, gate_up, down, gate_up_bias, down_bias, *(lora or ()), shared_reduced
        )

    cu = F.pad(ends, (1, 0))
    tile_n = (
        256 if save_preactivation and hidden % 256 == intermediate % 256 == 0 else 128
    )
    config = None if native else _config(rows.device, tile_n)
    deltas = down_a = down_b = preactivation = None
    if local_routes is not None:
        from .routing.rows import DispatchRows
        from .weights.blockscaled import LocalGateActivation

        order, inverse, top_k = local_routes
        if lora is not None and shared_reduced is None:
            raise ValueError("local gate dispatch requires routed LoRA features")
        if (
            lora is None
            and gated
            and isinstance(gate_up, NativePeerWeight)
            and gate_up.weight_format in (DType.MXFP8, DType.NVFP4)
            and is_native_weight(down)
            and save_preactivation is not None
            and gate_up_bias is None
            and down_bias is None
            and top_k > 1
        ):
            act = LocalGateActivation.apply(
                rows, order, inverse, cu, gate_up, top_k, activation, save_preactivation
            )
            return project_down(act, down, partial(_project_bank, cu=cu), combine)
        if (
            is_dense_weight(gate_up)
            and (not gate_up.requires_grad or top_k > 1)
            and save_preactivation is not None
        ):
            preactivation = _GatherGate.apply(rows, gate_up, cu, local_routes, config)
        else:
            tokens = order // top_k
            if (
                isinstance(gate_up, MXFP8TrainingWeight)
                and save_preactivation is not None
                and top_k > 1
            ):
                gate_up = gate_up.with_routed_input(
                    rows, tokens, lambda x, indices: x.index_select(0, indices)
                )
            rows = DispatchRows.apply(rows, tokens, inverse, top_k)
    if isinstance(gate_up, MXFP8TrainingWeight) and gate_up.waves is not None:
        # The last wave also fences the gathered shared-A features for LoRA.
        preactivation = gate_up.project(rows, cu)
    if lora is not None:
        if shared_reduced is None:
            shared_reduced = lora_linear(rows, source_weight(lora).to(rows.dtype))
        # Grouped BF16 GEMMs use 16-byte vectors along the rank dimension.
        padding = -rank % 8
        shared_reduced = pad_shared(shared_reduced, padding, gated=gated)
        gate_b, up_b, down_a, down_b = expert_factors(lora, padding)
        deltas = gate_deltas(shared_reduced, gate_b, up_b, cu)
        down_a = down_a.to(shared_reduced.dtype)
        down_b = down_b.to(shared_reduced.dtype)

    if preactivation is None:
        preactivation = _project_bank(rows, gate_up, cu, config)
    expert_ids = None
    if gate_up_bias is not None or down_bias is not None:
        expert_ids = torch.searchsorted(
            cu[1:],
            torch.arange(preactivation.size(0), device=rows.device, dtype=cu.dtype),
            right=True,
        )
    if gate_up_bias is not None:
        assert expert_ids is not None
        preactivation = _add_expert_bias(preactivation, gate_up_bias, expert_ids, cu)
    # Keep the post-LoRA values in BF16 instead of retaining both wide deltas
    # and the activation for backward when there is no compression policy.
    if gated and deltas is not None and torch.is_grad_enabled():
        save_preactivation = save_preactivation or DType.BF16
    act, low = expert_activation(
        preactivation,
        activation,
        save_preactivation,
        deltas=deltas,
        down_a=down_a,
        ends=cu[1:],
    )

    def project_output(x: Tensor, bank: ExpertWeight) -> Tensor:
        reduced = low
        if reduced is None and down_a is not None:
            reduced = FactorProjection.apply(x, down_a, cu)
        if reduced is not None and down_bias is None and not is_native_weight(bank):
            assert down_b is not None
            return _ExpertProjection.apply(
                x, bank, cu, config, project_down_lora(reduced, down_b)
            )
        out = _project_bank(x, bank, cu, config)
        if down_bias is not None:
            assert expert_ids is not None
            out = _add_expert_bias(out, down_bias, expert_ids, cu)
        if reduced is not None:
            assert down_b is not None
            out = out + project_down_lora(reduced, down_b)
        return out

    return project_down(act, down, project_output, combine)
