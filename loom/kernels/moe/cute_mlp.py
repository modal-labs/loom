"""Rank-local Blackwell gated MoE. Input and output rows are expert-sorted.

QuACK supplies the CuTeDSL grouped GEMM mainloops. Loom supplies the W13
projection/activation and W2 input-gradient/activation-adjoint epilogues.
Optional shared-outer LoRA uses the same interleaved preactivation/dpreact.
"""

from __future__ import annotations

from collections.abc import Callable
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
from ..triton_utils import next_power_of_2
from .torch_mlp import is_native_weight

if TYPE_CHECKING:
    from quack.gemm_config import GemmConfig

    from .blockscaled import _NativeWeight
    from .mxfp8_training import MXFP8TrainingWeight
    from .peer_pipeline import GateWaves
    from .torch_mlp import DecodableWeight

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


class _FactorProjection(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, bank: Tensor, cu: Tensor) -> Tensor:
        from ..quack import gemm

        ctx.save_for_backward(x, bank, cu)
        return gemm(x, bank.mT, cu_seqlens_m=cu, tuned=False)

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        x, bank, cu = ctx.saved_tensors
        dx, dw = _factor_gradients(
            grad,
            x,
            bank,
            cu,
            input_grad=ctx.needs_input_grad[0],
            weight_grad=ctx.needs_input_grad[1],
        )
        return dx, dw, None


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
            from .peer_gate import gate_mm
            from .peer_pipeline import project_waves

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


class _GatherGateCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    config: GemmConfig | None
    top_k: int


class _GatherGate(Function):
    """Project local tokens directly, avoiding a top-k expansion of the input."""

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
        ctx.save_for_backward(bank, cu, inverse)
        ctx.config = config
        tokens = (order // ctx.top_k).int()
        return gemm(rows, bank.mT, cu_seqlens_m=cu, A_idx=tokens, tuned=False)

    @staticmethod
    def backward(
        ctx: _GatherGateCtx, grad: Tensor
    ) -> tuple[Tensor, None, None, None, None]:
        from .routed_gather import gather_sum

        bank, cu, inverse = ctx.saved_tensors
        dx = _project(grad.contiguous(), bank, cu, ctx.config)
        return gather_sum(dx, inverse, ctx.top_k), None, None, None, None


class _InterleaveFactors(Function):
    """Combine two rank-r expands into one rank-2r interleaved expansion."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        gate: Tensor,
        up: Tensor,
        dtype: torch.dtype,
    ) -> Tensor:
        experts, intermediate, rank = gate.shape
        w = torch.zeros(
            (experts, 2 * intermediate, 2 * rank), device=gate.device, dtype=dtype
        )
        w[:, ::2, :rank].copy_(gate)
        w[:, 1::2, rank:].copy_(up)
        return w

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        rank = grad.size(-1) // 2
        return grad[:, ::2, :rank], grad[:, 1::2, rank:], None


class _RoutedMLPCtx(FunctionCtx[Tensor, Tensor, *tuple[Tensor | None, ...]]):
    packed_gate_up: DecodableWeight | None
    packed_down: DecodableWeight | None
    activation: str | MoEActivation
    config: GemmConfig | None


class _RoutedMLP(Function):
    @staticmethod
    def forward(
        ctx: _RoutedMLPCtx,
        rows: Tensor | None,
        cu: Tensor,
        gate_up: Tensor | DecodableWeight | None,
        down: Tensor | DecodableWeight,
        gate_delta: Tensor | None,
        down_a: Tensor | None,
        down_b: Tensor | None,
        config: GemmConfig | None,
        shared: Tensor | None,
        factor_bank: Tensor | None,
        projection_stream: torch.cuda.Stream | None,
        activation: str | MoEActivation,
    ) -> Tensor:
        from ..quack import gemm
        from .cute_epilogues import expert_epilogues

        gate_up_act, gate_up_lora_act, _, _ = expert_epilogues(activation)
        ctx.activation = activation

        if factor_bank is not None:
            assert shared is not None
            # The base result is available as C; the completed shared-A program
            # and its expansion are first consumed by this fused activation.
            if projection_stream is not None:
                main = torch.cuda.current_stream(shared.device)
                main.wait_stream(projection_stream)
                shared.record_stream(main)
            activations = gate_up_lora_act(
                shared,
                factor_bank.mT,
                gate_delta,
                cu_seqlens_m=cu,
                config=config,
                tuned=False,
            )
        else:
            assert gate_up is not None and rows is not None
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
        elif factor_bank is not None:
            assert down_b is not None
            base = _project(act, _values(down).mT, cu, config)
            reduced = gemm(act, down_a.mT, cu_seqlens_m=cu, tuned=False)
            out = torch.addmm(base, reduced, down_b.T)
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
            shared if ctx.needs_input_grad[9] else None,
            factor_bank if ctx.needs_input_grad[8] else None,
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
            shared,
            factor_bank,
        ) = ctx.saved_tensors
        grad = grad.contiguous()
        if gate_up is None:
            gate_up = ctx.packed_gate_up
        if down is None:
            down = ctx.packed_down
        assert down is not None
        kwargs = {"cu_seqlens_m": cu, "config": ctx.config, "tuned": False}
        need = ctx.needs_input_grad
        need_preact = any(need[j] for j in (0, 2, 4, 8, 9))
        dpre = d_down_a = d_down_b = None
        if down_a is not None:
            assert down_b is not None
            if reduced is not None:
                d_down_b = grad.T @ reduced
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
        dx = d_gate_up = d_down = d_shared = d_factor_bank = None
        if dpre is not None:
            if need[0]:
                assert gate_up is not None
                dx = _project(dpre, _values(gate_up), cu, ctx.config)
            if rows is not None:
                d_gate_up = gemm(dpre.T, rows, cu_seqlens_k=cu, tuned=False)
            if factor_bank is not None:
                d_shared = gemm(dpre, factor_bank, cu_seqlens_m=cu, tuned=False)
            if shared is not None:
                d_factor_bank = gemm(dpre.T, shared, cu_seqlens_k=cu, tuned=False)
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
            d_shared,
            d_factor_bank,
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
    from .activation import gated_activation

    def project(x: Tensor, bank: ExpertBank) -> Tensor:
        if is_native_weight(bank):
            return bank.project(x, cu)
        return _ExpertProjection.apply(x, bank, cu, config)

    expert_ids = None
    if gate_up_bias is not None or down_bias is not None:
        expert_ids = torch.searchsorted(
            cu[1:],
            torch.arange(rows.size(0), device=rows.device, dtype=cu.dtype),
            right=True,
        )
    if preactivation is None:
        preactivation = project(rows, gate_up)
    if gate_up_bias is not None:
        assert expert_ids is not None
        preactivation = _add_expert_bias(preactivation, gate_up_bias, expert_ids, cu)
    if save_preactivation is not None:
        from .recompute import checkpointed_activation

        act, low = checkpointed_activation(
            preactivation,
            *(deltas or (None, None)),
            activation,
            save_preactivation,
            down_a=down_a,
            ends=cu[1:],
            use_cute=True,
        )
    else:
        act = gated_activation(preactivation, *(deltas or ()), activation=activation)
        low = None
    if combine is not None:
        from torch.utils.checkpoint import checkpoint

        assert low is not None and down_b is not None

        def project_and_mix(x: Tensor, w: Tensor, reduced: Tensor, b: Tensor) -> Tensor:
            values = _ExpertProjection.apply(
                x, w, cu, config, None, F.linear(reduced, b)
            )
            return combine(values)

        # Use the exact forward operand for dScores. Reconstructing it from
        # the compressed gate/up save changes the router's gradients.
        return checkpoint(
            project_and_mix,
            act,
            down,
            low,
            down_b,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    if low is not None and down_bias is None and isinstance(down, Tensor):
        assert down_b is not None
        return _ExpertProjection.apply(
            act, down, cu, config, None, F.linear(low, down_b)
        )
    out = project(act, down)
    if down_bias is not None:
        assert expert_ids is not None
        out = _add_expert_bias(out, down_bias, expert_ids, cu)
    if down_a is not None:
        assert down_b is not None
        if low is None:
            low = _FactorProjection.apply(act, down_a, cu)
        out = out + F.linear(low, down_b)
    return out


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
    schedule: str = "base",
    projection_stream: torch.cuda.Stream | None = None,
    tile_m: int = 128,
    tile_n: int | None = None,
    cluster_m: int = 1,
    cluster_n: int = 1,
) -> Tensor:
    """Apply one MoE layer's local experts to sorted BF16 rows on Blackwell.

    ends contains exclusive row ends in expert order. It must be int32,
    nondecreasing, and end at M. Repeated ends denote empty experts. gate_up is [E,2I,H] with interleaved
    gate/up rows and down is [E,H,I]. Each bank is a BF16 tensor (trainable or
    frozen), a frozen packed weight, or a prepared native block-scaled
    bank. The caller owns routing and combine.
    With local_routes=(order, inverse, top_k), rows are unexpanded source
    tokens. Frozen gates can gather directly from the source tokens. Pass
    combine to include a local reduction in the down projection checkpoint.

    activation selects standard SwiGLU, the GPT-OSS clipped gate with up bias 1,
    or Inkling's softcapped SwiGLU. All compute the nonlinearity in FP32.
    Optional per-expert gate_up_bias [E,2I] and down_bias [E,H] use a
    separate activation kernel and are added before their BF16 LoRA residuals.

    lora contains gate_A [r,H], gate_B [E,I,r], up_A [r,H], up_B [E,I,r],
    down_A [E,r,I], and down_B [H,r], in that order. FP32 master tensors
    compute in BF16. shared_reduced optionally supplies the routed [M,2r]
    gate-A/up-A result already computed before dispatch; gradients flow back
    through it to the source inputs and shared factors.

    For BF16 GEMMs, the base schedule fuses gating into the wide W13 projection.
    The adapter schedule runs W13 first and gates inside a rank-2r expansion GEMM.
    An optional CUDA projection_stream overlaps the shared-A projection with
    W13 on the caller's stream; with a precomputed shared_reduced the stream
    identifies its producer. The native block-scaled base schedule also overlaps
    W13 and shared A; its pointwise kernel combines LoRA residuals and activation,
    and its adjoint computes all three input gradients in one launch.
    """
    activation = MoEActivation(activation).value
    if rows.ndim != 2 or rows.dtype != torch.bfloat16 or not rows.is_cuda:
        raise ValueError("routed_mlp requires a 2D CUDA BF16 input")
    if torch.cuda.get_device_capability(rows.device)[0] != 10:
        raise ValueError("routed_mlp requires a Blackwell SM100/SM103 GPU")
    experts, width, hidden = gate_up.shape
    intermediate = width // 2
    if (
        width % 2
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
    native_gate = gate_up if is_native_weight(gate_up) else None
    native = native_gate is not None
    pointwise = (
        activation == MoEActivation.CLAMPED_SWIGLU
        or save_preactivation is not None
        or native
        or gate_up_bias is not None
        or down_bias is not None
        or bool(gate_waves)
    )
    if native != is_native_weight(down) or (native and type(gate_up) is not type(down)):
        raise ValueError("both expert banks must use the same native block-scaled path")
    if native and schedule != "base":
        raise ValueError("native block-scaled MMA currently uses the base schedule")
    if schedule not in ("base", "adapter"):
        raise ValueError("schedule must be 'base' or 'adapter'")
    if schedule == "adapter" and lora is None:
        raise ValueError("the adapter schedule requires LoRA factors")
    if projection_stream is not None and (
        (schedule != "adapter" and not pointwise)
        or lora is None
        or projection_stream.device != rows.device
    ):
        raise ValueError(
            "projection_stream requires LoRA, the adapter or separate activation schedule, and the input device"
        )
    if shared_reduced is not None and lora is None:
        raise ValueError("shared_reduced requires LoRA factors")
    if lora is not None:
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
        # All-to-all can deliver no tokens to this rank. Retain zero gradients
        # for every differentiable input without launching a zero-tile GEMM.
        if projection_stream is not None and shared_reduced is not None:
            stream = torch.cuda.current_stream(rows.device)
            stream.wait_stream(projection_stream)
            shared_reduced.record_stream(stream)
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
    delta = deltas = down_a = down_b = factor_bank = shared = preactivation = None
    if local_routes is not None:
        from .blockscaled import (
            LocalGateActivation,
            NativeMXFP8Weight,
            NativeNVFP4Weight,
        )
        from .routed_rows import DispatchRows

        order, inverse, top_k = local_routes
        if gate_waves is not None or (lora is not None and shared_reduced is None):
            raise ValueError(
                "local gate dispatch requires routed LoRA features and no waves"
            )
        if (
            lora is None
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
            return down.project(act, cu)
        if (
            isinstance(gate_up, Tensor)
            and not gate_up.requires_grad
            and save_preactivation is not None
            and gate_up_bias is None
            and down_bias is None
            and projection_stream is None
            and schedule == "base"
        ):
            preactivation = _GatherGate.apply(rows, gate_up, cu, local_routes, config)
        else:
            rows = DispatchRows.apply(rows, order // top_k, inverse, top_k)
    if gate_waves:
        # The last wave also fences the gathered shared-A features for LoRA.
        preactivation = (
            native_gate.project(rows, cu, waves=gate_waves)
            if native_gate is not None
            else _ExpertProjection.apply(rows, gate_up, cu, config, gate_waves)
        )
    if lora is not None:
        gate_a, gate_b, up_a, up_b, down_a, down_b = lora
        if not gate_waves and (
            schedule == "adapter" or (pointwise and projection_stream is not None)
        ):
            if projection_stream is not None and shared_reduced is None:
                # Capture input readiness BEFORE enqueuing W13. Waiting on
                # the main stream after the base launch would serialize A.
                projection_stream.wait_stream(torch.cuda.current_stream(rows.device))
            if native_gate is not None:
                preactivation = native_gate.project(rows, cu)
            elif pointwise:
                preactivation = _ExpertProjection.apply(rows, gate_up, cu, config)
            else:
                delta = _ExpertProjection.apply(rows, gate_up, cu, config)
        if shared_reduced is None:
            with torch.cuda.stream(projection_stream):
                shared_reduced = F.linear(
                    rows, torch.cat((gate_a, up_a)).to(rows.dtype)
                )
                if projection_stream is not None:
                    for tensor in (rows, gate_a, up_a):
                        tensor.record_stream(projection_stream)
        # Grouped BF16 GEMMs use 16-byte vectors along the rank dimension.
        # Pad operands only; checkpoint tensors and their gradients retain r.
        extra = -rank % 8
        if extra:
            with torch.cuda.stream(projection_stream):
                shared_reduced = F.pad(
                    shared_reduced.reshape(-1, 2, rank), (0, extra)
                ).flatten(1)
            gate_b, up_b = F.pad(gate_b, (0, extra)), F.pad(up_b, (0, extra))
            down_a = F.pad(down_a, (0, 0, 0, extra))
            down_b = F.pad(down_b, (0, extra))
        if schedule == "adapter" and not pointwise:
            shared = shared_reduced
            factor_bank = _InterleaveFactors.apply(gate_b, up_b, rows.dtype)
        else:
            if projection_stream is not None:
                # W13 has already launched; only the low-rank expansions need A.
                stream = torch.cuda.current_stream(rows.device)
                stream.wait_stream(projection_stream)
                shared_reduced.record_stream(stream)
            gate_r, up_r = shared_reduced.chunk(2, dim=-1)
            gate = _FactorProjection.apply(
                gate_r.contiguous(), gate_b.to(rows.dtype), cu
            )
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
    # With a factor bank the wide projection's gradients flow through _ExpertProjection.
    return _RoutedMLP.apply(
        rows if factor_bank is None else None,
        cu,
        gate_up if factor_bank is None else None,
        down,
        delta,
        down_a,
        down_b,
        config,
        shared,
        factor_bank,
        projection_stream,
        activation,
    )
