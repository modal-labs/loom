"""Publish block-scaled source tokens and gather NVFP4 W13 over NVLink."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from ...numerics import DType
from ..triton_utils import next_power_of_2
from .blockscaled import NativeNVFP4Weight
from .gated_mxfp8_backward import _save_preact_mxfp8
from .inkling_dequant_cuda import _nvfp4_candidate
from .nvlink import PeerPlan
from .peer_slots import PeerSlots


@triton.jit
def _pack_source_rows(
    X: tl.tensor,
    Packed: tl.tensor,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * K + col, col < K, 0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    encoder = tl.minimum(tl.div_rn(1536.0, maximum), 3.4028234663852886e38)
    decoder = tl.div_rn(1.0, encoder)
    outer = maximum * (1.0 / 1536.0)
    blocks = x.reshape(WIDTH // 16, 16)
    bmax = tl.max(tl.abs(blocks), 1)
    p6, s6, err6 = _nvfp4_candidate(
        blocks, bmax * (encoder * (1.0 / 6.0)), decoder, outer, WIDTH // 16
    )
    p4, s4, err4 = _nvfp4_candidate(
        blocks, bmax * (encoder * 0.25), decoder, outer, WIDTH // 16
    )
    use4 = err4 < err6
    packed = tl.where(use4[:, None], p4, p6).reshape(WIDTH // 2)
    pair = tl.arange(0, WIDTH // 2)
    group = tl.arange(0, WIDTH // 16)
    record = Packed.to(tl.pointer_type(tl.uint8)) + row * STRIDE
    tl.store(record + pair, packed, pair < K // 2)
    tl.store(record + K // 2 + group, tl.where(use4, s4, s6), group < K // 16)
    tl.store((record + STRIDE - 4).to(tl.pointer_type(tl.float32)), outer)


@triton.jit
def _pack_mxfp8_rows(
    X: tl.tensor,
    Packed: tl.tensor,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * TILE
    col = start + tl.arange(0, TILE)
    x = tl.load(X + row * K + col, col < K, 0)
    even, odd = tl.split(x.reshape(TILE // 2, 2))
    record = Packed + row * STRIDE
    # Saved preactivations use the same RNE E4M3 pairs and one scale per 32.
    _save_preact_mxfp8(record, record + K, even, odd, start // 2, K // 2, TILE // 2)


def _record_layout(k: int, fmt: DType = DType.NVFP4) -> tuple[int, int, int]:
    """Bytes of codes, values per scale, and padded byte stride per source row."""
    alignment = 32 if k < 64 else 128
    codes = k if fmt == DType.MXFP8 else k // 2
    sf_vec = 16 if fmt == DType.NVFP4 else 32
    payload = codes + k // sf_vec + (4 if fmt == DType.NVFP4 else 0)
    return codes, sf_vec, (payload + alignment - 1) // alignment * alignment


def _mx_destination(
    x: torch.Tensor, route: PeerPlan, fmt: DType
) -> tuple[torch.Tensor, int]:
    m, k = x.shape
    destination = route.buffers[0][0]
    _, _, stride = _record_layout(k, fmt)
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not k
        or k % 32
        or destination.device != x.device
        or m > route.max_rows
        or m * stride > min(destination.nbytes, 2 * route.max_rows * k)
    ):
        raise ValueError(
            "expected contiguous BF16 tokens with width divisible by 32 and sufficient peer storage"
        )
    return destination.view(torch.uint8), stride


def publish_mxfp4_rows(x: torch.Tensor, route: PeerPlan) -> None:
    """Quantize each source token once, writing E2M1 codes and E8M0 scales to peer memory."""
    from .mxfp4_cast import encode_mxfp4_rows

    destination, stride = _mx_destination(x, route, DType.MXFP4)
    encode_mxfp4_rows(x, destination, record_stride=stride)


def publish_mxfp8_rows(x: torch.Tensor, route: PeerPlan) -> None:
    """Write E4M3 codes and E8M0 scales directly to each source token's peer record."""
    destination, stride = _mx_destination(x, route, DType.MXFP8)
    m, k = x.shape
    if m:
        tile = min(2048, next_power_of_2(k))
        with torch.cuda.device(x.device):
            _pack_mxfp8_rows[(m, triton.cdiv(k, tile))](
                x, destination, k, stride, tile, num_warps=2
            )


def publish_nvfp4_rows(
    x: torch.Tensor,
    plan: PeerPlan,
    *,
    peer_slots: PeerSlots | None = None,
) -> None:
    """Write local packed tokens. Caller fences old readers and publishes to peers."""
    m, k = x.shape
    if peer_slots is None:
        destination = plan.buffers[0][0]
        _, _, stride = _record_layout(k)
    else:
        _, destination = peer_slots.buffers()
        stride = destination.stride(0) * destination.element_size()
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or k % 32
        or m > plan.max_rows
        or m * stride > destination.nbytes
        or (peer_slots is None and m * stride > 2 * plan.max_rows * k)
        or stride < k // 2 + k // 16 + 4
    ):
        raise ValueError(
            "expected contiguous BF16 tokens with width divisible by 32 and sufficient peer storage"
        )
    if m:
        _pack_source_rows[(m,)](
            x,
            destination,
            k,
            stride,
            next_power_of_2(k),
            num_warps=8,
            enable_fp_fusion=False,
        )


@triton.jit
def _peer_gather_nvfp4_w13(
    Ptrs: tl.tensor,
    Source: tl.tensor,
    CU: tl.tensor,
    Weight: tl.tensor_descriptor,
    Table: tl.tensor,
    Codes: tl.tensor_descriptor,
    BlockScales: tl.tensor_descriptor,
    GATHER4: tl.constexpr,
    PEER_STRIDE: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    SW: tl.tensor,
    OuterW: tl.tensor,
    Out: tl.tensor,
    Scratch: tl.tensor,
    Ready: tl.tensor,
    CACHE: tl.constexpr,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
    ETILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    # Expert starts need no host reads or padding. One extra row tile per
    # expert in virtual tile space absorbs the previous ragged boundary.
    pid = tl.program_id(0)
    nt: tl.constexpr = triton.cdiv(N, BN)
    # Keep the N tiles of this source block adjacent on the launch grid.
    tile_m = pid // nt
    tile_n = pid % nt
    expert_ids = tl.arange(0, ETILE)
    starts = tl.load(CU + expert_ids, expert_ids < E, 0x7FFFFFFF)
    expert = (
        tl.sum(
            ((expert_ids < E) & (starts // BM + expert_ids <= tile_m)).to(tl.int32), 0
        )
        - 1
    )
    start = tl.load(CU + expert)
    end = tl.load(CU + expert + 1)
    row_start = start + (tile_m - start // BM - expert) * BM
    if row_start >= end:
        return
    row = row_start + tl.arange(0, BM)
    slot = tl.load(Source + row, row < end, -1)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    # The upper bits identify the owner; the low bits identify its top-k slot.
    owner = slot >> 32
    token = (slot & 0xFFFFFFFF) // TOPK
    if GATHER4:
        # An out-of-bounds positive TMA row returns zero for padded routes.
        index = tl.where(valid, owner * PEER_STRIDE + token, TABLE_ROWS).to(tl.int32)
        raw_addr = Table.to(tl.int64) + index.to(tl.int64) * STRIDE
    else:
        raw_addr = tl.load(Ptrs + owner) + token * STRIDE
    addr = raw_addr.to(tl.pointer_type(tl.uint8))
    if CACHE:
        # CAS elects a producer from *resident* CTAs. The winner never waits,
        # and publishes its complete tile with GPU-scope release ordering.
        local = Scratch + row[:, None].to(tl.int64) * STRIDE
        was = tl.atomic_cas(Ready + tile_m, 0, 1, sem="acq_rel")
        if was == 0:
            for j in range(triton.cdiv(STRIDE, 256)):
                cc = j * 256 + tl.arange(0, 256)
                data = tl.load(
                    addr[:, None] + cc[None, :],
                    valid[:, None] & (cc[None, :] < STRIDE),
                    0,
                )
                tl.store(
                    local + cc[None, :],
                    data,
                    (row[:, None] < end) & (cc[None, :] < STRIDE),
                )
            tl.debug_barrier()
            tl.atomic_xchg(Ready + tile_m, 2, sem="release")
        else:
            ready = was
            while ready != 2:
                ready = tl.atomic_add(Ready + tile_m, 0, sem="acquire")
        raw_addr = Scratch.to(tl.int64) + row.to(tl.int64) * STRIDE
        addr = raw_addr.to(tl.pointer_type(tl.uint8))
    n = tile_n * BN + tl.arange(0, BN)
    pairs = tl.arange(0, BK // 2)
    groups = tl.arange(0, BK // 16)
    # QuACK stores each expert's scale table in contiguous 128x4 scale atoms.
    n_tiles: tl.constexpr = triton.cdiv(N, 128)
    g_tiles: tl.constexpr = triton.cdiv(K // 16, 4)
    sf_atom_base = (expert.to(tl.int64) * n_tiles + n // 128) * g_tiles
    sf_inner = (n % 32) * 16 + ((n % 128) // 32) * 4
    acc = tl.full((BM, BN), 0, tl.float32)
    for chunk in range(triton.cdiv(K, BK)):
        pk = chunk * (BK // 2) + pairs
        gk = chunk * (BK // 16) + groups
        if GATHER4:
            a = Codes.gather(index, chunk * (BK // 2))
            sa = BlockScales.gather(index, K // 2 + chunk * (BK // 16))
            scale_a = tl.where(gk[None, :] < K // 16, sa, 0).to(
                tl.float8e4nv, bitcast=True
            )
        else:
            a = tl.load(
                addr[:, None] + pk[None, :], valid[:, None] & (pk[None, :] < K // 2), 0
            )
            scale_a = tl.load(
                addr[:, None] + K // 2 + gk[None, :],
                valid[:, None] & (gk[None, :] < K // 16),
                0,
            ).to(tl.float8e4nv, bitcast=True)
        b = Weight.load([expert * N + tile_n * BN, chunk * (BK // 2)])
        sb = (
            (sf_atom_base[:, None] + gk[None, :] // 4) * 512
            + sf_inner[:, None]
            + gk[None, :] % 4
        )
        scale_b = tl.load(SW + sb, (n[:, None] < N) & (gk[None, :] < K // 16), 0).to(
            tl.float8e4nv, bitcast=True
        )
        acc = tl.dot_scaled(a, scale_a, "e2m1", b.T, scale_b, "e2m1", acc)
    outer_a = tl.load((raw_addr + STRIDE - 4).to(tl.pointer_type(tl.float32)), valid, 0)
    outer_w = tl.load(OuterW + expert)
    out = acc * (outer_a * outer_w)[:, None]
    tl.store(
        Out + row[:, None].to(tl.int64) * N + n[None, :],
        out,
        (row[:, None] < end) & (n[None, :] < N),
    )


def gather_gate_up(
    source: torch.Tensor,
    cu: torch.Tensor,
    bank: NativeNVFP4Weight,
    plan: PeerPlan,
    topk: int,
    *,
    cache_tiles: bool | None = None,
    peer_slots: PeerSlots | None = None,
) -> torch.Tensor:
    """Run frozen W13 on routed peer NVFP4 rows. Caller provides its dX adjoint."""
    e, n, k = bank.shape
    m = source.numel()
    w = bank.forward_operand
    if (
        bank.expert_scales is None
        or cu.shape != (e + 1,)
        or cu.dtype != torch.int32
        or source.dtype != torch.int64
        or topk < 1
        or k % 32
        or n % 32
        or not w.qdata.mT.is_contiguous()
        or not w.scale.is_contiguous()
    ):
        raise ValueError("invalid frozen native NVFP4 bank or expert route offsets")
    out = torch.empty((m, n), device=source.device, dtype=torch.bfloat16)
    if m:
        # GB200 peer replay at H=4608: wider K/N tiles reduce repeated peer reads.
        wide = n >= 1024 and k >= 1024 and k % 512 == 0
        bm, bn, bk, warps = (128, 256, 512, 8) if wide else (128, 128, 256, 4)
        stages = 2
        if peer_slots is not None:
            # gather4 requires at least 32 contiguous E4M3 scale bytes per row.
            bm, bn, bk, warps, stages = 128, 256, 512, 4, 3
        tile_rows = m // bm + e
        launch = (tile_rows * triton.cdiv(n, bn),)
        # The cache is local. It may exceed the staging space between
        # published source tokens and LoRA features on an expert-heavy rank.
        if peer_slots is not None and cache_tiles:
            raise ValueError("TMA gather4 reads the peer slot table directly")
        if cache_tiles is None:
            cache_tiles = peer_slots is None and plan.pointers.numel() > 2 and wide
        _, _, stride = _record_layout(k)
        if cache_tiles:
            scratch_offset = (plan.max_slots // topk) * stride
            scratch_end = scratch_offset + m * stride
            if scratch_end <= 2 * plan.max_rows * k:
                scratch = plan.buffers[0][0].view(torch.uint8)[
                    scratch_offset:scratch_end
                ]
            else:
                scratch = torch.empty(
                    m * stride, dtype=torch.uint8, device=source.device
                )
            ready = torch.zeros(tile_rows, device=source.device, dtype=torch.int32)
        else:
            scratch = ready = None
        table = codes = scales = None
        peer_stride = table_rows = 0
        if peer_slots is not None:
            table, _ = peer_slots.buffers()
            table = table.view(torch.uint8)
            peer_stride, table_rows = peer_slots.stride, table.size(0)
            stride = table.stride(0)
            codes = TensorDescriptor.from_tensor(table, [1, bk // 2])
            scales = TensorDescriptor.from_tensor(table, [1, bk // 16])
        weights = TensorDescriptor.from_tensor(
            w.qdata.mT.view(torch.uint8).view(e * n, k // 2), [bn, bk // 2]
        )
        _peer_gather_nvfp4_w13[launch](
            plan.pointers,
            source,
            cu,
            weights,
            table,
            codes,
            scales,
            peer_slots is not None,
            peer_stride,
            table_rows,
            w.scale.view(torch.uint8),
            bank.expert_scales,
            out,
            scratch,
            ready,
            cache_tiles,
            e,
            n,
            k,
            topk,
            stride,
            next_power_of_2(e),
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
        )
    return out
