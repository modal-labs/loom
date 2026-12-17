"""Transpose frozen NVFP4 expert weights and encode the dX GEMM operand on demand."""

from __future__ import annotations

import torch
import triton
from quack.blockscaled.operand import BlockScaledOperand
from torch import Tensor
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout

from ..rounding_rng import RoundingReservation
from ..triton_utils import next_power_of_2


@gluon.jit
def _scale_offset(
    row: gl.tensor, group: gl.tensor, group_tiles: gl.constexpr
) -> gl.tensor:
    return (
        ((row // 128) * group_tiles + group // 4) * 512
        + (row % 32) * 16
        + (row % 128 // 32) * 4
        + group % 4
    )


@gluon.jit
def _philox4x32(
    seed: gl.tensor, counter: gl.tensor
) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
    key0 = seed.to(gl.uint32)
    key1 = (seed >> 32).to(gl.uint32)
    word0 = counter.to(gl.uint32)
    word1 = (counter >> 32).to(gl.uint32)
    word2 = word0 ^ word0
    word3 = word2
    for lane in gl.static_range(10):
        a = gl.umulhi(word2, 0xCD9E8D57) ^ word1 ^ key0
        b = word2 * 0xCD9E8D57
        c = gl.umulhi(word0, 0xD2511F53) ^ word3 ^ key1
        d = word0 * 0xD2511F53
        word0, word1, word2, word3 = a, b, c, d
        key0 += 0x9E3779B9
        key1 += 0xBB67AE85
    return word0, word1, word2, word3


@gluon.jit
def _max_half_pairs(a: gl.tensor, b: gl.tensor) -> gl.tensor:
    return gl.inline_asm_elementwise(
        "max.f16x2 $0,$1,$2;",
        constraints="=r,r,r",
        args=[a, b],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _encode_adjoint_rows(
    prod: gl.tensor,
    maximum: gl.tensor,
    outer: gl.tensor,
    rounding: gl.tensor,
    dest: gl.tensor,
    dstsf: gl.tensor,
    expert: gl.tensor,
    home: gl.tensor,
    group_n: gl.tensor,
    group_k: gl.tensor,
    lane: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    output_layout: gl.constexpr,
    quartet_layout: gl.constexpr,
) -> None:
    weight = prod.to(gl.float32) * outer
    block_max = maximum.to(gl.float32) * gl.abs(outer)
    if rounding is None:
        weight = weight.to(gl.bfloat16).to(gl.float32)
        block_max = block_max.to(gl.bfloat16).to(gl.float32)
    # A stochastic block needs an upper neighbor up to 448; nearest-even allows
    # the midpoint at 464. Adding the low mantissa bits implements this exponent carry.
    carry: gl.constexpr = 0x17FFFF if rounding is None else 0x1FFFFF
    magnitude = block_max.to(gl.uint32, bitcast=True)
    byte = gl.maximum(0, ((magnitude + carry) >> 23).to(gl.int32) - 8)
    inv = ((254 - byte) << 23).to(gl.float32, bitcast=True)
    inverse_blocks = gl.expand_dims(inv, 2)
    # Broadcast the block exponents back into the layout of the four-element stores.
    blocks = weight.reshape(BK // 2, BN // 32, 32)
    inverse_blocks = gl.convert_layout(inverse_blocks, blocks.type.layout)
    scaled = gl.convert_layout(
        (blocks * inverse_blocks).reshape(BK // 2, BN), output_layout
    )
    if rounding is None:
        row = (
            2
            * (
                group_k * (BK // 2)
                + gl.arange(
                    0, BK // 2, layout=gl.constexpr(SliceLayout(1, output_layout))
                )
            )
            + lane
        )
        col = group_n * BN + gl.arange(
            0, BN, layout=gl.constexpr(SliceLayout(0, output_layout))
        )
        gl.store(
            dest + (expert * K + row[:, None]) * N + col[None, :],
            scaled.to(gl.float8e4nv),
            mask=row[:, None] < K if K % BK else None,
        )
    else:
        even, odd_values = gl.split(scaled.reshape(BK // 2, BN // 2, 2))
        w0, w2 = gl.split(even.reshape(BK // 2, BN // 4, 2))
        w1, w3 = gl.split(odd_values.reshape(BK // 2, BN // 4, 2))
        pair_rows = group_k * (BK // 2) + gl.arange(
            0, BK // 2, layout=gl.constexpr(SliceLayout(1, quartet_layout))
        )
        quart = group_n * (BN // 4) + gl.arange(
            0, BN // 4, layout=gl.constexpr(SliceLayout(0, quartet_layout))
        )
        output_quartet = (
            (expert * K + pair_rows[:, None] * 2 + lane) * (N // 4) + quart[None, :]
        ).to(gl.uint64)
        # One thread uses all four Philox words for quartets in rows
        # 0,2,4,6 (or 1,3,5,7). E4M3x4 uses each 16-bit half for two
        # values, reversing the bits for the second value of each pair.
        random_layout: gl.constexpr = BlockedLayout(
            [2, 1], [4, 8], [gl.num_warps(), 1], [1, 0]
        )
        row_group = group_k * (BK // 8) + gl.arange(
            0, BK // 8, layout=gl.constexpr(SliceLayout(1, random_layout))
        )
        col_quartet = group_n * (BN // 4) + gl.arange(
            0, BN // 4, layout=gl.constexpr(SliceLayout(0, random_layout))
        )
        counter = ((home * (K // 8) + row_group[:, None]) * 2 + lane) * (
            N // 4
        ) + col_quartet[None, :]
        # Empty guest slots have zero outer scale. Their padding still needs
        # valid output bytes, but every weight is exact and needs no Philox.
        if outer == 0.0:
            noise = gl.full((BK // 2, BN // 4), 0, gl.uint32, layout=w0.type.layout)
        else:
            a, b, c, d = _philox4x32(
                gl.load(rounding), gl.load(rounding + 1) + counter.to(gl.uint64)
            )
            words = gl.join(gl.join(a, c), gl.join(b, d)).reshape(BK // 8, BN // 4, 4)
            noise = words.permute(0, 2, 1).reshape(BK // 2, BN // 4)
            noise = gl.convert_layout(noise, w0.type.layout)
        codes = gl.inline_asm_elementwise(
            "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
            constraints="=r,f,f,f,f,r",
            args=[w0, w1, w2, w3, noise],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        gl.store(
            dest.to(gl.pointer_type(gl.uint32)) + output_quartet,
            gl.convert_layout(codes, quartet_layout),
            mask=pair_rows[:, None] * 2 < K if K % BK else None,
        )
    # Coalesce the much narrower scale writes independently of the E4M3 data.
    scale_layout: gl.constexpr = BlockedLayout(
        [1, 1], [32, 1], [gl.num_warps(), 1], [0, 1]
    )
    row = (
        group_k * BK
        + gl.arange(0, BK // 2, layout=gl.constexpr(SliceLayout(1, scale_layout))) * 2
        + lane
    )
    group = group_n * (BN // 32) + gl.arange(
        0, BN // 32, layout=gl.constexpr(SliceLayout(0, scale_layout))
    )
    if gl.cdiv(K, 128) * gl.cdiv(N, 128) * 512 >= 2**31:
        row = row.to(gl.int64)
    scale_offset = _scale_offset(row[:, None], group[None, :], gl.cdiv(N, 128))
    gl.store(
        dstsf + expert * gl.cdiv(K, 128) * gl.cdiv(N, 128) * 512 + scale_offset,
        gl.convert_layout(byte.to(gl.uint8), scale_layout),
        mask=row[:, None] < K if K % BK else None,
    )


@gluon.jit
def _requantize_tile(
    packed: gl.tensor,
    sf: gl.tensor,
    outer: gl.tensor,
    out: gl.tensor,
    dstsf: gl.tensor,
    rounding: gl.tensor,
    source: gl.tensor,
    expert: gl.tensor,
    home: gl.tensor,
    group_n: gl.tensor,
    group_k: gl.tensor,
    N: gl.constexpr,
    K: gl.constexpr,
    BK: gl.constexpr,
) -> None:
    warps: gl.constexpr = gl.num_warps()
    BN: gl.constexpr = 32
    # Each warp reads the same packed subtile it later writes transposed. Only
    # byte-sized E2M1 pairs change lanes before the exact FP16x2 expansion.
    input_layout: gl.constexpr = BlockedLayout([1, 4], [4, 8], [1, warps], [1, 0])
    output_layout: gl.constexpr = BlockedLayout([8, 4], [4, 8], [warps, 1], [1, 0])
    quartet_layout: gl.constexpr = BlockedLayout([8, 1], [4, 8], [warps, 1], [1, 0])
    n = group_n * BN + gl.arange(
        0, BN, layout=gl.constexpr(SliceLayout(1, input_layout))
    )
    k = group_k * (BK // 2) + gl.arange(
        0, BK // 2, layout=gl.constexpr(SliceLayout(0, input_layout))
    )
    if (N * K) // 2 >= 2**31:
        n = n.to(gl.int64)
    packed_pairs = gl.load(
        packed + source * N * (K // 2) + n[:, None] * (K // 2) + k[None, :],
        mask=k[None, :] < K // 2 if K % BK else None,
        other=0 if K % BK else None,
    )
    packed_pairs = gl.convert_layout(packed_pairs.permute(1, 0), output_layout)
    # Load scales once for two expanded weight rows.
    pair_rows = group_k * (BK // 2) + gl.arange(
        0, BK // 2, layout=gl.constexpr(SliceLayout(1, output_layout))
    )
    cols = group_n * BN + gl.arange(
        0, BN, layout=gl.constexpr(SliceLayout(0, output_layout))
    )
    if gl.cdiv(N, 128) * gl.cdiv(K, 64) * 512 >= 2**31:
        cols = cols.to(gl.int64)
    block_scale = gl.load(
        sf
        + source * gl.cdiv(N, 128) * gl.cdiv(K, 64) * 512
        + _scale_offset(cols[None, :], pair_rows[:, None] // 8, gl.cdiv(K, 64)),
        mask=pair_rows[:, None] < K // 2 if K % BK else None,
        other=0.0 if K % BK else None,
    ).to(gl.float16)
    # Block scales and E2M1 product fit exactly in binary16, including subnormals.
    prod = gl.inline_asm_elementwise(
        "{ .reg .b8 b; .reg .b32 d,s; cvt.u8.u32 b,$1; cvt.rn.f16x2.e2m1x2 d,b; mov.b32 s,{$2,$2}; mul.rn.f16x2 $0,d,s; }",
        constraints="=r,r,h",
        args=[packed_pairs.to(gl.uint32), block_scale.to(gl.uint16, bitcast=True)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )
    maxima = gl.reduce(
        (prod & 0x7FFF7FFF).reshape(BK // 2, BN // 32, 32), 2, _max_half_pairs
    )
    for lane in gl.static_range(2):
        products = (prod >> (16 * lane)).to(gl.uint16).to(gl.float16, bitcast=True)
        maximum = (maxima >> (16 * lane)).to(gl.uint16).to(gl.float16, bitcast=True)
        _encode_adjoint_rows(
            products,
            maximum,
            gl.load(outer + source),
            rounding,
            out,
            dstsf,
            expert,
            home,
            group_n,
            group_k,
            lane,
            N,
            K,
            BN,
            BK,
            output_layout,
            quartet_layout,
        )


@gluon.jit
def _requantize_nvfp4_adjoint(
    packed: gl.tensor,
    sf: gl.tensor,
    outer: gl.tensor,
    out: gl.tensor,
    dstsf: gl.tensor,
    rounding: gl.tensor,
    N: gl.constexpr,
    K: gl.constexpr,
    BK: gl.constexpr,
    HOME_EXPERTS: gl.constexpr,
) -> None:
    group_n = gl.program_id(1)
    group_k = gl.program_id(0)
    expert = gl.program_id(2).to(gl.int64)
    home = expert
    if HOME_EXPERTS:
        # Guest slot E+i holds the donor's expert i. Only the Philox
        # counter uses its home index, all tensor accesses use the slot.
        home = gl.where(expert < HOME_EXPERTS, expert, expert - HOME_EXPERTS)
        rounding = rounding + 2 * expert
    _requantize_tile(
        packed,
        sf,
        outer,
        out,
        dstsf,
        rounding,
        expert,
        expert,
        home,
        group_n,
        group_k,
        N,
        K,
        BK,
    )


def requantize_nvfp4_adjoint(
    forward_operand: BlockScaledOperand,
    expert_scales: Tensor,
    *,
    rounding: RoundingReservation | None = None,
    replica_rounding: Tensor | None = None,
) -> BlockScaledOperand:
    """Decode the forward bank directly into a transposed, block-scaled MXFP8 operand.

    Supply SeedGenerator.reserve_rounding(E*K*N) for stochastic rounding of the
    full-precision decoded values. Each Philox counter covers 16 weights.
    Replicated banks instead supply the owner's (seed, start block) per slot.
    Omitting the reservation uses the cached weight path's BF16 decoding and
    nearest-even rounding.
    """
    values = forward_operand.qdata.mT
    scales = forward_operand.scale
    if values.ndim != 3 or values.dtype != torch.float4_e2m1fn_x2:
        raise ValueError("expected a packed [expert,output,input/2] NVFP4 weight bank")
    experts, n, pairs = values.shape
    k = 2 * pairs
    if (
        min(experts, n, k) == 0
        or n % 32
        or k % 32
        or not values.is_cuda
        or not values.is_contiguous()
        or not scales.is_contiguous()
        or scales.shape != (experts, triton.cdiv(n, 128), triton.cdiv(k, 64), 32, 4, 4)
        or scales.dtype != torch.float8_e4m3fn
        or expert_scales.shape != (experts,)
        or expert_scales.dtype != torch.float32
        or not expert_scales.is_contiguous()
        or expert_scales.device != values.device
        or scales.device != values.device
    ):
        raise ValueError(
            "expected contiguous native NVFP4 weights, block scales and per-expert scales on CUDA"
        )
    device = values.device
    home_experts = 0
    if replica_rounding is not None:
        if (
            rounding is not None
            or experts % 2
            or replica_rounding.shape != (experts, 2)
            or replica_rounding.dtype != torch.uint64
            or replica_rounding.device != device
            or not replica_rounding.is_contiguous()
        ):
            raise ValueError(
                "expected one Philox seed and offset per home and guest slot"
            )
        rng = replica_rounding
        home_experts = experts // 2
        rng.record_stream(torch.cuda.current_stream(device))
    else:
        rng = (
            rounding.device_state(experts * k * n, device)
            if rounding is not None
            else None
        )
    out = torch.empty((experts, k, n), device=device, dtype=torch.float8_e4m3fn)
    sf_shape = (experts, triton.cdiv(k, 128), triton.cdiv(n, 128), 32, 4, 4)
    allocate = torch.zeros if k % 128 or n % 128 else torch.empty
    out_sf = allocate(sf_shape, device=device, dtype=torch.uint8)
    # A masked tail keeps wide tiles on widths such as GPT-OSS's 2880.
    bk = min(256, next_power_of_2(k))
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        for tensor in (values, scales, expert_scales):
            tensor.record_stream(stream)
        _requantize_nvfp4_adjoint[(triton.cdiv(k, bk), n // 32, experts)](
            values.view(torch.uint8),
            scales,
            expert_scales,
            out,
            out_sf,
            rng,
            n,
            k,
            bk,
            home_experts,
            num_warps=4,
        )
    return BlockScaledOperand.from_parts(
        out.mT, out_sf.view(torch.float8_e8m0fnu), "mxfp8_e4m3", quant_dim=-2
    )
