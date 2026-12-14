"""MXFP8 for saved gate/up preactivations and expert-interleaved adjoints."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.target_info import cuda_capability_geq

from ...layers.moe_config import MoEActivation
from ..blockscaled_cast import _scale_buffer
from ..rounding_rng import RoundingReservation
from ..triton_utils import next_power_of_2
from .activation import _gate_terms, decode_blocks


@triton.jit
def _block_power(maximum: tl.tensor, STOCHASTIC: tl.constexpr) -> tl.tensor:
    # RNE allows the half-ulp at the top code. SR needs an upper neighbor
    # for every non-representable magnitude, so round the block scale up.
    limit: tl.constexpr = 96 if STOCHASTIC else 104
    return tl.maximum(
        -127,
        tl.minimum(127, (maximum >> 7) - 135 + ((maximum & 127) > limit).to(tl.int32)),
    )


@triton.jit
def _encode_pairs(a: tl.tensor, b: tl.tensor, inv: tl.tensor) -> tl.tensor:
    return tl.inline_asm_elementwise(
        "{ .reg .b32 x,i; mov.b32 x,{$1,$2}; mov.b32 i,{$3,$3}; mul.rn.bf16x2 x,x,i; cvt.rn.satfinite.e4m3x2.bf16x2 $0,x; }",
        constraints="=h,h,h,h",
        args=[a, b, inv],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def save_preact_mxfp8(
    values: tl.tensor,
    scales: tl.tensor,
    g: tl.tensor,
    u: tl.tensor,
    base: tl.tensor,
    size: tl.tensor,
    TILE: tl.constexpr,
) -> None:
    # Operate on 16 pairs per block. Unlike GEMM scales, saved activations
    # stay in plain row order with no padding at expert boundaries.
    a = g.to(tl.bfloat16).to(tl.uint16, bitcast=True).reshape(TILE // 16, 16)
    b = u.to(tl.bfloat16).to(tl.uint16, bitcast=True).reshape(TILE // 16, 16)
    maximum = tl.max(tl.maximum(a & 0x7FFF, b & 0x7FFF), 1).to(tl.int32)
    power = _block_power(maximum, False)
    if cuda_capability_geq(10):
        inv = ((127 - power) << 7).to(tl.uint16)
        codes = _encode_pairs(a, b, inv[:, None])
        idx = base + tl.arange(0, TILE)
        tl.store(
            values.to(tl.pointer_type(tl.uint16)) + idx, codes.reshape(TILE), idx < size
        )
    else:
        # Hopper converts FP32 pairs to E4M3. Scaling by a power of two is exact.
        inv_fp32 = ((127 - power) << 23).to(tl.float32, bitcast=True)
        pairs = tl.join(g, u).reshape(TILE // 16, 32).to(tl.bfloat16).to(tl.float32)
        scaled = (pairs * inv_fp32[:, None]).reshape(2 * TILE)
        pair = 2 * base + tl.arange(0, 2 * TILE)
        tl.store(values + pair, scaled.to(tl.float8e4nv), pair < 2 * size.to(tl.int64))
    group = base // 16 + tl.arange(0, TILE // 16)
    tl.store(scales + group, power + 127, group < size // 16)


# The dense SwiGLU kernel still imports the private name.
_save_preact_mxfp8 = save_preact_mxfp8


@triton.jit
def _gated_mxfp8_backward(
    pre: tl.tensor,
    gate_delta: tl.tensor,
    up_delta: tl.tensor,
    grad: tl.tensor,
    grad_lora: tl.tensor,
    cu: tl.tensor,
    codes: tl.tensor,
    scales: tl.tensor,
    gate_grad: tl.tensor,
    up_grad: tl.tensor,
    rounding: tl.tensor,
    pre_scales: tl.tensor,
    replay: tl.tensor,
    WIDTH: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXPERT_TILE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
) -> None:
    tiles: tl.constexpr = tl.cdiv(WIDTH, COLS)
    tile = tl.program_id(0)
    tile_m, tile_k = tile // tiles, tile % tiles
    experts = tl.arange(0, EXPERT_TILE)
    # Virtual tile starts leave room for each expert's partial final row tile.
    # The gradient matrices stay compact; only the scale rows are 128-aligned.
    starts = tl.load(cu + experts, experts < EXPERTS, 0x7FFFFFFF)
    expert = (
        tl.sum(
            ((starts // ROWS + experts <= tile_m) & (experts < EXPERTS)).to(tl.int32), 0
        )
        - 1
    )
    start, end = tl.load(cu + expert), tl.load(cu + expert + 1)
    local = (tile_m - start // ROWS - expert) * ROWS + tl.arange(0, ROWS)
    row = start + local
    col = tile_k * COLS + tl.arange(0, COLS)
    off = row[:, None].to(tl.int64) * WIDTH + col[None, :]
    valid = (row < end)[:, None] & (col < WIDTH)[None, :]
    pair = tile_k * (2 * COLS) + tl.arange(0, 2 * COLS)
    pair_off = row[:, None].to(tl.int64) * (2 * WIDTH) + pair[None, :]
    groups = tile_k * (COLS // 16) + tl.arange(0, COLS // 16)
    valid_group = (row < end)[:, None] & (groups < WIDTH // 16)[None, :]
    values = tl.load(
        pre + pair_off, (row < end)[:, None] & (pair < 2 * WIDTH)[None, :], 0.0
    ).to(tl.float32)
    if pre_scales is not None:
        offsets = row[:, None].to(tl.int64) * (WIDTH // 16) + groups[None, :]
        exponent = tl.load(pre_scales + offsets, valid_group, 0).to(tl.int32)
        values = decode_blocks(values.reshape(ROWS, COLS // 16, 32), exponent)
    g, u = tl.split(values.reshape(ROWS, COLS, 2))
    if gate_delta is not None:
        g = (
            (g + tl.load(gate_delta + off, valid, 0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        u = (
            (u + tl.load(up_delta + off, valid, 0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    gate, up, dg, du = _gate_terms(g, u, ACTIVATION, True)
    dy = tl.load(grad + off, valid, 0).to(tl.float32)
    if grad_lora is not None:
        dy = (
            (dy + tl.load(grad_lora + off, valid, 0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    dg = (dy * up * dg).to(tl.bfloat16)
    du = (dy * gate * du).to(tl.bfloat16)
    if gate_grad is not None:
        tl.store(gate_grad + off, dg, valid)
        tl.store(up_grad + off, du, valid)
    if replay is not None:
        if ACTIVATION == "softcapped_swiglu":
            # The forward uses approximate tanh, the derivative uses full precision.
            gate, up, _, _ = _gate_terms(g, u, ACTIVATION, False)
        tl.store(replay + off, gate * up, valid)
    # One 32-element MX block contains 16 interleaved gate/up pairs.
    mag = tl.maximum(
        dg.to(tl.uint16, bitcast=True) & 0x7FFF, du.to(tl.uint16, bitcast=True) & 0x7FFF
    )
    maximum = tl.max(mag.reshape(ROWS, COLS // 16, 16), 2).to(tl.int32)
    power = _block_power(maximum, rounding is not None)
    inv = ((127 - power) << 7).to(tl.uint16)
    a = dg.reshape(ROWS, COLS // 16, 16).to(tl.uint16, bitcast=True)
    b = du.reshape(ROWS, COLS // 16, 16).to(tl.uint16, bitcast=True)
    if rounding is None:
        q = _encode_pairs(a, b, inv[:, :, None])
        tl.store(
            codes.to(tl.pointer_type(tl.uint16)) + off, q.reshape(ROWS, COLS), valid
        )
    else:
        group_col = tile_k * (COLS // 2) + tl.arange(0, COLS // 2)
        group = row[:, None].to(tl.int64) * (WIDTH // 2) + group_col[None, :]
        seed, first = tl.load(rounding), tl.load(rounding + 1)
        # Eight gate/up pairs form a row-major 16-element Philox block.
        block_col = tile_k * (COLS // 8) + tl.arange(0, COLS // 8)
        block = row[:, None].to(tl.int64) * (WIDTH // 8) + block_col[None, :]
        r0, r1, r2, r3 = tl.randint4x(seed, first + block.to(tl.uint64), n_rounds=10)
        random_bytes = tl.join(tl.join(r0, r2), tl.join(r1, r3)).reshape(
            ROWS, COLS // 2
        )
        inv_scale = inv.to(tl.bfloat16, bitcast=True).to(tl.float32)[:, :, None]
        g = a.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_scale
        u = b.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_scale
        g0, g1 = tl.split(g.reshape(ROWS, COLS // 2, 2))
        u0, u1 = tl.split(u.reshape(ROWS, COLS // 2, 2))
        q = tl.inline_asm_elementwise(
            "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
            constraints="=r,f,f,f,f,r",
            args=[g0, u0, g1, u1, random_bytes],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        tl.store(
            codes.to(tl.pointer_type(tl.uint32)) + group,
            q,
            (row < end)[:, None] & (group_col < WIDTH // 2)[None, :],
        )
    pm = (start // 128 + expert) * 128 + local
    scale_index = (
        ((pm.to(tl.int64) // 128)[:, None] * tl.cdiv(WIDTH, 64) + groups[None, :] // 4)
        * 512
        + (pm % 32)[:, None] * 16
        + (pm % 128 // 32)[:, None] * 4
        + groups[None, :] % 4
    )
    tl.store(scales + scale_index, (power + 127).to(tl.uint8), valid_group)


def gated_mxfp8_backward(
    pre: Tensor,
    gate_delta: Tensor,
    up_delta: Tensor,
    grad: Tensor,
    cu: Tensor,
    activation: str | MoEActivation,
    *,
    grad_lora: Tensor | None = None,
    rounding: RoundingReservation | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return interleaved E4M3 codes, ragged E8M0 scales and BF16 gate/up gradients.

    Supply a separate LoRA adjoint to accumulate the two branches in BF16 before
    differentiating the gate. Supply a reservation for stochastic MXFP8
    encoding. Both modes preserve the BF16 gradients used by the LoRA factors.
    """
    deltas = grad.new_empty(grad.shape), grad.new_empty(grad.shape)
    result = _launch_gated_backward(
        pre,
        gate_delta,
        up_delta,
        grad,
        cu,
        activation,
        grad_lora,
        rounding,
        deltas=deltas,
    )
    return *result, *deltas


def gated_mxfp8_replay_backward(
    pre: Tensor,
    pre_scales: Tensor | None,
    grad: Tensor,
    cu: Tensor,
    activation: str | MoEActivation,
    *,
    grad_lora: Tensor | None = None,
    rounding: RoundingReservation | None = None,
    reuse_grad_lora: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Recover the BF16 activation for down-A while encoding the gate/up adjoint.

    The saved projection already includes the LoRA additions. A row-major E8M0
    scale per 32 elements identifies MXFP8 storage. Only the adjoint uses SR.
    """
    # Each tile reads its LoRA gradient before writing the same positions.
    # The caller can reuse a private GEMM result for the reconstructed activation.
    if reuse_grad_lora:
        if grad_lora is None or not grad_lora.is_contiguous():
            raise ValueError(
                "activation replay needs a contiguous LoRA gradient buffer"
            )
        replay = grad_lora
    else:
        replay = grad.new_empty(grad.shape)
    deltas = grad.new_empty(grad.shape), grad.new_empty(grad.shape)
    result = _launch_gated_backward(
        pre,
        None,
        None,
        grad,
        cu,
        activation,
        grad_lora,
        rounding,
        pre_scales,
        replay,
        deltas,
    )
    return *result, *deltas, replay


def _validate_preactivation(pre: Tensor, pre_scales: Tensor | None) -> None:
    if (
        pre.ndim != 2
        or pre.dtype != (torch.bfloat16 if pre_scales is None else torch.float8_e4m3fn)
        or not pre.is_contiguous()
        or pre.size(1) % 32
        or (
            pre_scales is not None
            and (
                pre_scales.shape != (pre.size(0), pre.size(1) // 32)
                or pre_scales.dtype != torch.uint8
                or pre_scales.device != pre.device
                or not pre_scales.is_contiguous()
            )
        )
    ):
        raise ValueError("Expected interleaved BF16 or rowwise MXFP8 preactivations")


def _launch_gated_backward(
    pre: Tensor,
    gate_delta: Tensor | None,
    up_delta: Tensor | None,
    grad: Tensor,
    cu: Tensor,
    activation: str | MoEActivation,
    grad_lora: Tensor | None,
    rounding: RoundingReservation | None,
    pre_scales: Tensor | None = None,
    replay: Tensor | None = None,
    deltas: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    _validate_preactivation(pre, pre_scales)
    if (
        grad.dtype != torch.bfloat16
        or grad.shape != (pre.size(0), pre.size(1) // 2)
        or grad.device != pre.device
        or (gate_delta is None) != (up_delta is None)
        or any(
            t is not None
            and (
                t.dtype != grad.dtype
                or t.device != grad.device
                or t.shape != grad.shape
            )
            for t in (gate_delta, up_delta, grad_lora)
        )
        or any(t is not None and not t.is_contiguous() for t in (gate_delta, up_delta))
    ):
        raise ValueError(
            "Expected interleaved BF16 or MXFP8 preactivations and matching BF16 gradients"
        )
    # One 32-element block corresponds to 16 columns of the upstream gradient.
    scales = _scale_buffer(grad, cu, 16)
    rng_state = (
        None if rounding is None else rounding.device_state(pre.numel(), pre.device)
    )
    codes = torch.empty_like(pre, dtype=torch.float8_e4m3fn)
    dg, du = deltas or (None, None)
    rows, width = grad.shape
    if rows:
        # SR uses eight pairs per Philox block. A narrower two-warp tile
        # keeps that ratio and leaves more room for the extra replay store.
        tile_rows = 4 if rng_state is not None else 2
        tile_cols, warps = (
            (128, 2) if replay is not None and rng_state is not None else (256, 4)
        )
        if deltas is None:
            # One warp covers 4 x 128 gate/up pairs without BF16 LoRA stores.
            tile_rows, tile_cols, warps = 4, 128, 1
        experts = cu.numel() - 1
        grid = ((rows // tile_rows + experts) * triton.cdiv(width, tile_cols),)
        with torch.cuda.device(pre.device):
            _gated_mxfp8_backward[grid](
                pre,
                gate_delta,
                up_delta,
                grad.contiguous(),
                None if grad_lora is None else grad_lora.contiguous(),
                cu,
                codes,
                scales,
                dg,
                du,
                rng_state,
                pre_scales,
                replay,
                width,
                experts,
                next_power_of_2(experts),
                MoEActivation(activation).value,
                tile_rows,
                tile_cols,
                num_warps=warps,
            )
    return codes, scales.view(torch.float8_e8m0fnu)
