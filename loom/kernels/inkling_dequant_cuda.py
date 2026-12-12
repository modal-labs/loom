"""Inkling checkpoint decode and ragged, group-scaled activation encoders for Blackwell."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    V,
    S,
    Outer,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    Size,
    NVFP4: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    mask = i < Size
    if NVFP4:
        packed = tl.load(V + i // 2, mask, 0).to(tl.int32)
        code = (packed >> (4 * (i % 2))) & 15
        m = code & 7
        frac = (m & 1).to(tl.float32) * 0.5
        val = tl.where(
            m < 2, frac, (1.0 + frac) * tl.exp2(((m >> 1) - 1).to(tl.float32))
        )
        val = tl.where(code >= 8, -val, val)
        scale = tl.load(S + i // 16, mask).to(tl.float32)
        outer = tl.load(Outer + i // (N * K), mask, 0)
        decoded = (val * scale) * outer
    else:
        val = tl.load(V + i, mask).to(tl.float32)
        byte = tl.load(S + i // 32, mask, 127).to(tl.int32)
        # Build the power of two exactly, including 2**-127 (a subnormal FP32).
        exponent = tl.where(byte == 0, 0x00400000, byte << 23)
        scale = exponent.to(tl.float32, bitcast=True)
        decoded = tl.where(byte == 255, float("nan"), val * scale)
    tl.store(Out + i, decoded.to(tl.bfloat16), mask)


def decode_into(bank, out):
    _, n, k = bank.shape
    nvfp4 = bank.expert_scales is not None
    with torch.cuda.device(out.device):
        _decode[(triton.cdiv(out.numel(), 1024),)](
            bank.values,
            bank.block_scales,
            bank.expert_scales if nvfp4 else bank.block_scales,
            out,
            n,
            k,
            out.numel(),
            nvfp4,
            1024,
        )


@triton.jit
def _cast_mxfp8(
    X,
    CU,
    Q,
    S,
    K: tl.constexpr,
    E: tl.constexpr,
    E_TILE: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
):
    # Assign a tile to exactly one expert. Padding the launch coordinates
    # lets lanes coalesce scale writes across rows even at a ragged boundary.
    tile_row = tl.program_id(0)
    experts = tl.arange(0, E_TILE)
    starts = tl.load(CU + experts, experts < E, 0x7FFFFFFF)
    expert = (
        tl.sum(
            ((starts // ROW_TILE + experts <= tile_row) & (experts < E)).to(tl.int32), 0
        )
        - 1
    )
    start, end = tl.load(CU + expert), tl.load(CU + expert + 1)
    local = (tile_row - start // ROW_TILE - expert) * ROW_TILE + tl.arange(0, ROW_TILE)
    row = start + local
    col = tl.program_id(1) * COL_TILE + tl.arange(0, COL_TILE)
    addr = row[:, None].to(tl.int64) * K + col[None, :]
    valid = (row[:, None] < end) & (col[None, :] < K)
    x = tl.load(X + addr, valid, 0).to(tl.float32).reshape(ROW_TILE, COL_TILE // 32, 32)
    maximum = tl.max(tl.abs(x), 2)
    bits = maximum.to(tl.int32, bitcast=True)
    # A maximum at 464 rounds to E4M3's finite 448 by nearest-even.
    power = ((bits >> 23) & 255) - 127 - 8 + ((bits & 0x7FFFFF) > 0x680000)
    power = tl.maximum(-127, tl.minimum(127, power))
    normalized = tl.maximum(
        -448.0, tl.minimum(448.0, x * tl.exp2((-power).to(tl.float32))[:, :, None])
    )
    tl.store(Q + addr, normalized.reshape(ROW_TILE, COL_TILE), valid)

    padded_row = (start // 128 + expert) * 128 + local
    groups = tl.program_id(1) * (COL_TILE // 32) + tl.arange(0, COL_TILE // 32)
    # CUTLASS scale atoms have physical layout [m_tile,k_tile,32,4,4].
    sf_index = (
        (
            (padded_row.to(tl.int64) // 128)[:, None] * tl.cdiv(K, 128)
            + groups[None, :] // 4
        )
        * 512
        + (padded_row % 32)[:, None] * 16
        + ((padded_row % 128) // 32)[:, None] * 4
        + groups[None, :] % 4
    )
    valid_scale = (row[:, None] < end) & (groups[None, :] < K // 32)
    tl.store(S + sf_index, (power + 127).to(tl.uint8), valid_scale)


def cast_mxfp8_rows(x, cu):
    """Dynamically encode rows plus ragged QuACK scale layout in one launch."""
    m, k = x.shape
    e = cu.numel() - 1
    scale_tiles_m = triton.cdiv(m, 128) + e - 1
    scale_tiles_k = triton.cdiv(k // 32, 4)
    scales = torch.empty(
        (1, scale_tiles_m, scale_tiles_k, 32, 4, 4), device=x.device, dtype=torch.uint8
    )
    if k // 32 % 4:
        # A tail scale tile is still loaded by the tensor core. Keep its
        # unused scales finite so zero-padded K lanes cannot produce NaNs.
        scales.zero_()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    with torch.cuda.device(x.device):
        row_tile, col_tile = 16, min(512, triton.next_power_of_2(k))
        _cast_mxfp8[(m // row_tile + e, triton.cdiv(k, col_tile))](
            x, cu, q, scales, k, e, triton.next_power_of_2(e), row_tile, col_tile
        )
    return q, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _nvfp4_candidate(x, scale, decoder, outer, GROUPS: tl.constexpr):
    sf = tl.minimum(scale, 448.0).to(tl.float8e4nv)
    s = sf.to(tl.float32)
    inv = tl.minimum(tl.div_rn(1.0, s * decoder), 3.4028234663852886e38)
    z = x * inv[:, None]
    even, odd = tl.split(tl.reshape(z, (GROUPS, 8, 2)))
    # E2M1 RNE pack/unpack in hardware. Store even lanes in the low nibble.
    pair, decoded = tl.inline_asm_elementwise(
        """{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $3, $2;
             cvt.u32.u8 $0, b; cvt.rn.f16x2.e2m1x2 $1, b; }""",
        constraints="=r,=r,f,f",
        args=[even, odd],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    even = (decoded & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    odd = (decoded >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    rounded = tl.reshape(tl.join(even, odd), (GROUPS, 16))
    error = tl.abs((rounded * s[:, None]) * outer - x)
    # Adjacent-pair reduction order and a strict tie break match the SGLang
    # Inkling reference. Fast math could flip near-tie decisions.
    e0, e1 = tl.split(tl.reshape(error, (GROUPS, 8, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 4, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 2, 2)))
    e0, e1 = tl.split(tl.reshape(e0 + e1, (GROUPS, 2)))
    return pair.to(tl.uint8), sf.to(tl.uint8, bitcast=True), e0 + e1


@triton.jit
def _cast_nvfp4(
    X,
    CU,
    Q,
    S,
    W_OUTER,
    ROW_OUTER,
    K: tl.constexpr,
    E: tl.constexpr,
    E_TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    x = tl.load(X + row.to(tl.int64) * K + cols, cols < K, 0).to(tl.float32)
    amax = tl.max(tl.abs(x), 0)
    # Inkling's activation denominator is 1536 (6*256). Weight denominator
    # comes from the checkpoint separately and is often 2688 (6*448).
    encoder = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
    decoder = tl.div_rn(1.0, encoder)
    outer = amax * (1.0 / 1536.0)
    groups = tl.arange(0, WIDTH // 16)
    blocks = tl.reshape(x, (WIDTH // 16, 16))
    bmax = tl.max(tl.abs(blocks), 1)
    p6, s6, err6 = _nvfp4_candidate(
        blocks, bmax * (encoder * (1.0 / 6.0)), decoder, outer, WIDTH // 16
    )
    p4, s4, err4 = _nvfp4_candidate(
        blocks, bmax * (encoder * 0.25), decoder, outer, WIDTH // 16
    )
    use4 = err4 < err6
    packed = tl.reshape(tl.where(use4[:, None], p4, p6), (WIDTH // 2,))
    pairs = tl.arange(0, WIDTH // 2)
    tl.store(Q + row.to(tl.int64) * (K // 2) + pairs, packed, pairs < K // 2)
    experts = tl.arange(0, E_TILE)
    ends = tl.load(CU + experts + 1, experts < E, 0x7FFFFFFF)
    expert = tl.sum((row >= ends).to(tl.int32), 0)
    start = tl.load(CU + expert)
    pm = (start // 128 + expert) * 128 + row - start
    sk = (
        ((pm.to(tl.int64) // 128) * tl.cdiv(K // 16, 4) + groups // 4) * 512
        + (pm % 32) * 16
        + ((pm % 128) // 32) * 4
        + groups % 4
    )
    tl.store(S + sk, tl.where(use4, s4, s6), groups < K // 16)
    tl.store(ROW_OUTER + row, outer * tl.load(W_OUTER + expert))


def cast_nvfp4_rows(x, cu, expert_scales):
    """Per-token Four-Over-Six MAE encoder and combined row/expert output multiplier."""
    m, k = x.shape
    e = cu.numel() - 1
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty(
        (1, triton.cdiv(m, 128) + e - 1, triton.cdiv(k // 16, 4), 32, 4, 4),
        device=x.device,
        dtype=torch.uint8,
    )
    if k // 16 % 4:
        scales.zero_()
    outer = torch.empty(m, device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _cast_nvfp4[(m,)](
            x,
            cu,
            q,
            scales,
            expert_scales,
            outer,
            k,
            e,
            triton.next_power_of_2(e),
            triton.next_power_of_2(k),
            num_warps=8,
            enable_fp_fusion=False,
        )
    return q.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn), outer


@triton.jit
def _rescale(G, S, Y, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = row.to(tl.int64) * N + cols
    x = tl.load(G + offset, cols < N, 0)
    tl.store(Y + offset, (x * tl.load(S + row)).to(tl.bfloat16), cols < N)


def rescale_nvfp4_output(accumulator, scales):
    m, n = accumulator.shape
    out = torch.empty((m, n), device=accumulator.device, dtype=torch.bfloat16)
    with torch.cuda.device(out.device):
        _rescale[(m, triton.cdiv(n, 1024))](accumulator, scales, out, n, 1024)
    return out
