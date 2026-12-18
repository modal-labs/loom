"""Rank-local Blackwell gated MoE. Input and output rows are expert-sorted.

QuACK supplies the CuTeDSL grouped GEMM mainloops. Loom supplies the W13
projection/activation and W2 input-gradient/activation-adjoint epilogues.
Optional shared-outer LoRA uses the same interleaved preactivation/dpreact.
"""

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
from ..linear.lora import lora_linear, weight_gradient
from ..triton_utils import next_power_of_2
from .recompute import checkpointed_activation, project_down
from .torch_mlp import is_native_weight

if TYPE_CHECKING:
    from quack.gemm_config import GemmConfig

    from .peer.pipeline import GateWaves
    from .torch_mlp import DecodableWeight
    from .weights.blockscaled import _NativeWeight
    from .weights.mxfp8_training import MXFP8TrainingWeight

    ExpertBank = Tensor | DecodableWeight | _NativeWeight | MXFP8TrainingWeight


@lru_cache(maxsize=32)
def _config(
    device: torch.device, tile_m: int, tile_n: int, cluster_m: int, cluster_n: int
) -> GemmConfig:
    from quack.gemm_config import default_config

    return replace(
        default_config(device),
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
    )


def _values(bank: Tensor | DecodableWeight) -> Tensor:
    # Keep only resident low-precision weights between forward and backward.
    return bank if isinstance(bank, torch.Tensor) else bank.dequantize()


def _project(
    x: Tensor,
    weights: Tensor,
    cu: Tensor,
    config: GemmConfig | None,
    residual: Tensor | None = None,
) -> Tensor:
    from quack.gemm_interface import gemm_tuned

    out = x.new_empty((x.size(0), weights.size(-1)))
    gemm_tuned.fn(x, weights, out, C=residual, cu_seqlens_m=cu, config=config)
    return out


def _factor_bank(bank: Tensor) -> Tensor:
    # Materialize the shared down-B only for the grouped GEMM.
    return bank.flatten(0, 1).contiguous() if bank.ndim == 4 else bank


class _FactorProjection(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, bank: Tensor, cu: Tensor) -> Tensor:
        from ..quack import gemm

        if bank.ndim == 4:
            # [experts, adapters, hidden, rank] with a zero expert stride.
            bank = bank[0].to(x.dtype).expand_as(bank)
        ctx.save_for_backward(x, bank, cu)
        return gemm(x, _factor_bank(bank).mT, cu_seqlens_m=cu, tuned=False)

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        x, bank, cu = ctx.saved_tensors
        dx, dw = _factor_gradients(
            grad,
            x,
            _factor_bank(bank) if ctx.needs_input_grad[0] else bank,
            cu,
            input_grad=ctx.needs_input_grad[0],
            weight_grad=ctx.needs_input_grad[1],
        )
        return dx, dw.view_as(bank) if dw is not None else None, None


def _factor_gradients(
    grad: Tensor,
    x: Tensor,
    bank: Tensor,
    cu: Tensor,
    *,
    input_grad: bool,
    weight_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    from ..quack import gemm

    grad = grad.contiguous()
    dx = gemm(grad, bank, cu_seqlens_m=cu, tuned=False) if input_grad else None
    dw = gemm(grad.T, x, cu_seqlens_k=cu, tuned=False) if weight_grad else None
    return dx, dw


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
        waves: GateWaves | None = None,
        residual: Tensor | None = None,
    ) -> Tensor:
        ctx.packed = None if isinstance(bank, torch.Tensor) else bank
        ctx.config = config
        ctx.residual = residual is not None
        ctx.save_for_backward(
            rows if ctx.needs_input_grad[1] else None,
            bank if isinstance(bank, Tensor) else None,
            cu,
        )
        weights = _values(bank).mT
        if residual is not None:
            from ..quack import bf16_residual

            return bf16_residual(
                rows, weights, residual, cu_seqlens_m=cu, config=config, tuned=False
            )["D"]
        if waves:
            from .peer.gate import gate_mm
            from .peer.pipeline import project_waves

            def project(x: Tensor, local: Tensor, out: Tensor) -> None:
                gate_mm(x, weights, local, out)

            return project_waves(rows, weights.size(-1), waves, project)
        return _project(rows, weights, cu, config)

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
        return dx, dw, None, None, None, grad if ctx.residual else None


def _project_bank(
    x: Tensor,
    bank: ExpertBank,
    cu: Tensor,
    config: GemmConfig | None = None,
    waves: GateWaves | None = None,
) -> Tensor:
    if is_native_weight(bank):
        return bank.project(x, cu, waves=waves)
    return _ExpertProjection.apply(x, bank, cu, config, waves)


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


class _RoutedMLPCtx(FunctionCtx[Tensor, Tensor, *tuple[Tensor | None, ...]]):
    packed_gate_up: DecodableWeight | None
    packed_down: DecodableWeight | None
    activation: str | MoEActivation
    config: GemmConfig | None


class _RoutedMLP(Function):
    @staticmethod
    def forward(
        ctx: _RoutedMLPCtx,
        rows: Tensor,
        cu: Tensor,
        gate_up: Tensor | DecodableWeight,
        down: Tensor | DecodableWeight,
        gate_delta: Tensor | None,
        down_a: Tensor | None,
        down_b: Tensor | None,
        config: GemmConfig | None,
        activation: str | MoEActivation,
    ) -> Tensor:
        from ..quack import gemm
        from .cute_epilogues import expert_epilogues

        gate_up_act, gate_up_lora_act, _, _ = expert_epilogues(activation)
        ctx.activation = activation

        epilogue = gate_up_act if gate_delta is None else gate_up_lora_act
        activations = epilogue(
            rows,
            _values(gate_up).mT,
            gate_delta,
            cu_seqlens_m=cu,
            config=config,
            tuned=False,
        )
        act = activations["activated"]
        reduced = None
        if down_a is None:
            out = _project(act, _values(down).mT, cu, config)
        else:
            assert down_b is not None
            reduced = gemm(act, down_a.mT, cu_seqlens_m=cu, tuned=False)
            residual = F.linear(reduced, down_b)
            out = _project(act, _values(down).mT, cu, config, residual=residual)
        # Tensor banks use save_for_backward for normal pytorch version checks.
        # Packed banks are immutable descriptors of non-trainable tensors.
        ctx.packed_gate_up = None if isinstance(gate_up, torch.Tensor) else gate_up
        ctx.packed_down = None if isinstance(down, torch.Tensor) else down
        ctx.config = config
        ctx.save_for_backward(
            cu,
            activations["D"],
            rows if ctx.needs_input_grad[2] else None,
            act if ctx.needs_input_grad[3] or ctx.needs_input_grad[5] else None,
            gate_up if isinstance(gate_up, Tensor) else None,
            down if isinstance(down, Tensor) else None,
            down_a,
            down_b,
            reduced if ctx.needs_input_grad[6] else None,
        )
        return out

    @staticmethod
    def backward(ctx: _RoutedMLPCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        from ..quack import gemm
        from .cute_epilogues import expert_epilogues

        _, _, down_dgrad_act, down_lora_dgrad_act = expert_epilogues(ctx.activation)

        (
            cu,
            preact,
            rows,
            act,
            gate_up,
            down,
            down_a,
            down_b,
            reduced,
        ) = ctx.saved_tensors
        grad = grad.contiguous()
        if gate_up is None:
            gate_up = ctx.packed_gate_up
        if down is None:
            down = ctx.packed_down
        assert down is not None
        kwargs = {"cu_seqlens_m": cu, "config": ctx.config, "tuned": False}
        need = ctx.needs_input_grad
        need_preact = need[0] or need[2] or need[4]
        dpre = d_down_a = d_down_b = None
        if down_a is not None:
            assert down_b is not None
            if reduced is not None:
                d_down_b = weight_gradient(grad, reduced)
            if need[5] or need_preact:
                d_reduced = grad @ down_b
                if need[5]:
                    assert act is not None
                    d_down_a = gemm(d_reduced.T, act, cu_seqlens_k=cu, tuned=False)
                if need_preact:
                    delta = gemm(d_reduced, down_a, cu_seqlens_m=cu, tuned=False)
                    dpre = down_lora_dgrad_act(
                        grad, _values(down), preact, delta=delta, **kwargs
                    )["D"]
        elif need_preact:
            dpre = down_dgrad_act(grad, _values(down), preact, **kwargs)["D"]
        dx = d_gate_up = d_down = None
        if dpre is not None:
            if need[0]:
                assert gate_up is not None
                dx = _project(dpre, _values(gate_up), cu, ctx.config)
            if rows is not None:
                d_gate_up = gemm(dpre.T, rows, cu_seqlens_k=cu, tuned=False)
        if need[3]:
            assert act is not None
            d_down = gemm(grad.T, act, cu_seqlens_k=cu, tuned=False)
        return (
            dx,
            None,
            d_gate_up,
            d_down,
            dpre if need[4] else None,
            d_down_a,
            d_down_b,
            None,
            None,
        )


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
    rows, width = grad.shape
    experts = cu.numel() - 1
    splits = min(32, max(1, triton.cdiv(rows, 512)))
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


def _pointwise_mlp(
    rows: Tensor,
    cu: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    deltas: tuple[Tensor, Tensor] | None,
    down_a: Tensor | None,
    down_b: Tensor | None,
    config: GemmConfig | None,
    activation: str | MoEActivation,
    preactivation: Tensor | None,
    gate_up_bias: Tensor | None,
    down_bias: Tensor | None,
    save_preactivation: DType | None,
    combine: Callable[[Tensor], Tensor] | None,
) -> Tensor:
    from ..activation.gated import gated_activation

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
    if activation == MoEActivation.CLAMPED_RELU2:
        from ..activation.relu2 import clamped_relu2

        act, low = clamped_relu2(preactivation, save_preactivation)
    elif save_preactivation is not None:
        act, low = checkpointed_activation(
            preactivation,
            *(deltas or (None, None)),
            activation,
            save_preactivation,
            down_a=down_a,
            ends=cu[1:],
        )
    else:
        act = gated_activation(preactivation, *(deltas or ()), activation=activation)
        low = None

    def project_output(x: Tensor, bank: ExpertBank) -> Tensor:
        if low is not None and down_bias is None and isinstance(bank, Tensor):
            assert down_b is not None
            return _ExpertProjection.apply(
                x, bank, cu, config, None, lora_linear(low, down_b)
            )
        out = _project_bank(x, bank, cu, config)
        if down_bias is not None:
            assert expert_ids is not None
            out = _add_expert_bias(out, down_bias, expert_ids, cu)
        if down_a is not None:
            assert down_b is not None
            reduced = low if low is not None else _FactorProjection.apply(x, down_a, cu)
            out = out + lora_linear(reduced, down_b)
        return out

    return project_down(act, down, project_output, combine)


def routed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    local_routes: tuple[Tensor, Tensor, int] | None = None,
    combine: Callable[[Tensor], Tensor] | None = None,
    lora: tuple[Tensor, ...] | None = None,
    shared_reduced: Tensor | None = None,
    gate_waves: GateWaves | None = None,
    save_preactivation: DType | None = None,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    tile_m: int = 128,
    tile_n: int | None = None,
    cluster_m: int = 1,
    cluster_n: int = 1,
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
    The non-gated path uses clamped squared ReLU without expert LoRA.
    Optional per-expert gate_up_bias [E,2I] and down_bias [E,H] use a
    separate activation kernel and are added before their BF16 LoRA residuals.

    lora contains gate_A [r,H], gate_B [E,I,r], up_A [r,H], up_B [E,I,r],
    down_A [E,r,I], and down_B [H,r], in that order. FP32 master tensors
    compute in BF16. shared_reduced optionally supplies the routed [M,2r]
    gate-A/up-A result already computed before dispatch; gradients flow back
    through it to the source inputs and shared factors.

    BF16 GEMMs can fuse gating into the wide W13 projection. Native block-scaled
    GEMMs use a pointwise kernel to combine LoRA residuals and activation.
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
    pointwise = (
        not gated
        or activation == MoEActivation.CLAMPED_SWIGLU
        or save_preactivation is not None
        or native
        or gate_up_bias is not None
        or down_bias is not None
        or bool(gate_waves)
    )
    if native != is_native_weight(down) or (native and type(gate_up) is not type(down)):
        raise ValueError("both expert banks must use the same native block-scaled path")
    if shared_reduced is not None and lora is None:
        raise ValueError("shared_reduced requires LoRA factors")
    if lora is not None:
        if not gated:
            raise ValueError("Routed LoRA factors require gated experts")
        gate_a, gate_b, up_a, up_b, down_a, down_b = lora
        rank = gate_a.size(0)
        expected = ((rank, hidden), (experts, intermediate, rank)) * 2 + (
            (experts, rank, intermediate),
            (hidden, rank),
        )
        if rank < 1 or any(
            v.shape != s or v.device != rows.device or not v.is_floating_point()
            for v, s in zip(lora, expected, strict=True)
        ):
            raise ValueError("invalid shapes or devices for shared-outer LoRA factors")
        routed_rows = rows.size(0) if local_routes is None else local_routes[0].numel()
        if shared_reduced is not None and (
            shared_reduced.shape != (routed_rows, 2 * rank)
            or shared_reduced.device != rows.device
            or shared_reduced.dtype != rows.dtype
        ):
            raise ValueError(
                "shared_reduced must be BF16 [rows, 2*rank] on the input device"
            )

    if not rows.size(0):
        # Retain zero gradients for every differentiable input without
        # launching a zero-tile GEMM.
        out = rows
        tensors = [
            gate_up,
            down,
            gate_up_bias,
            down_bias,
            *(lora or ()),
            shared_reduced,
        ]
        for value in tensors:
            value = getattr(value, "master", value)
            if isinstance(value, torch.Tensor) and value.requires_grad:
                out = out + value.narrow(0, 0, 0).sum().to(rows.dtype)
        return out

    cu = F.pad(ends, (1, 0))
    if tile_n is None:
        tile_n = (
            256
            if save_preactivation and hidden % 256 == intermediate % 256 == 0
            else 128
        )
    config = (
        None if native else _config(rows.device, tile_m, tile_n, cluster_m, cluster_n)
    )
    delta = deltas = down_a = down_b = preactivation = None
    if local_routes is not None:
        from .routing.rows import DispatchRows
        from .weights.blockscaled import (
            LocalGateActivation,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )

        order, inverse, top_k = local_routes
        if gate_waves is not None or (lora is not None and shared_reduced is None):
            raise ValueError(
                "local gate dispatch requires routed LoRA features and no waves"
            )
        if (
            lora is None
            and gated
            and isinstance(gate_up, (NativeMXFP8Weight, NativeNVFP4Weight))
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
            isinstance(gate_up, Tensor)
            and (not gate_up.requires_grad or top_k > 1)
            and save_preactivation is not None
        ):
            preactivation = _GatherGate.apply(rows, gate_up, cu, local_routes, config)
        else:
            from .weights.mxfp8_training import MXFP8TrainingWeight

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
    if gate_waves:
        # The last wave also fences the gathered shared-A features for LoRA.
        preactivation = _project_bank(rows, gate_up, cu, config, gate_waves)
    if lora is not None:
        gate_a, gate_b, up_a, up_b, down_a, down_b = lora
        if shared_reduced is None:
            shared_reduced = lora_linear(rows, torch.cat((gate_a, up_a)).to(rows.dtype))
        # Grouped BF16 GEMMs use 16-byte vectors along the rank dimension.
        # Pad operands only; checkpoint tensors and their gradients retain r.
        extra = -rank % 8
        if extra:
            shared_reduced = F.pad(
                shared_reduced.reshape(-1, 2, rank), (0, extra)
            ).flatten(1)
            gate_b, up_b = F.pad(gate_b, (0, extra)), F.pad(up_b, (0, extra))
            down_a = F.pad(down_a, (0, 0, 0, extra))
            down_b = F.pad(down_b, (0, extra))
        gate_r, up_r = shared_reduced.chunk(2, dim=-1)
        gate = _FactorProjection.apply(gate_r.contiguous(), gate_b.to(rows.dtype), cu)
        up = _FactorProjection.apply(up_r.contiguous(), up_b.to(rows.dtype), cu)
        if pointwise:
            deltas = gate, up
        else:
            delta = torch.stack((gate, up), dim=-1).flatten(1)
        down_a = down_a.to(shared_reduced.dtype)
        down_b = down_b.to(shared_reduced.dtype)
    if pointwise:
        return _pointwise_mlp(
            rows,
            cu,
            gate_up,
            down,
            deltas,
            down_a,
            down_b,
            config,
            activation,
            preactivation,
            gate_up_bias,
            down_bias,
            save_preactivation,
            combine,
        )
    return _RoutedMLP.apply(
        rows, cu, gate_up, down, delta, down_a, down_b, config, activation
    )
