"""Grouped gate/up GEMMs that leave room for concurrent peer transfers."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from loom.numerics import DType

from ...mxfp8 import scale_offset
from ...triton_utils import next_power_of_2
from ..weights.blockscaled import NativePeerWeight
from .nvlink import PeerPlan
from .pipeline import DEFAULT_GATE_CHUNK_ROWS, GateWaves, project_waves, stage_waves
from .projection import PackedRows
from .projection import project as project_rows
from .rows import pack_source_rows, record_layout


@triton.jit
def _gather_packed(
    PEERS: tl.tensor,
    SOURCE: tl.tensor,
    CU: tl.tensor,
    EXPERT_OUTER: tl.tensor,
    Q: tl.tensor,
    S: tl.tensor,
    OUTER: tl.tensor,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    CODE_BYTES: tl.constexpr,
    OUT_BYTES: tl.constexpr,
    STRIDE: tl.constexpr,
    SF_VEC: tl.constexpr,
    E: tl.constexpr,
    EW: tl.constexpr,
    WIDTH: tl.constexpr,
    SCALE_WIDTH: tl.constexpr,
    LOW: tl.tensor,
    LOW_WIDTH: tl.constexpr,
    LOW_TILE: tl.constexpr,
    LOW_BASE_BYTES: tl.constexpr,
    LOCAL: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slot = tl.load(SOURCE + row)
    owner = tl.maximum(slot >> 32, 0)
    token = (slot & 0xFFFFFFFF) // TOPK
    peer_base = PEERS.to(tl.int64) if LOCAL else tl.load(PEERS + owner)
    record = (peer_base + token * STRIDE).to(tl.pointer_type(tl.uint8))
    if not LOCAL and STRIDE % 16 == 0:
        record = tl.multiple_of(record, 16)
    col = tl.arange(0, WIDTH)
    q = tl.load(record + col, (col < CODE_BYTES) & (slot >= 0), 0)
    tl.store(Q + row.to(tl.int64) * OUT_BYTES + col, q, col < OUT_BYTES)
    ids = tl.arange(0, EW)
    ends = tl.load(CU + ids + 1, ids < E, 0x7FFFFFFF)
    expert = tl.sum((row >= ends).to(tl.int32), 0)
    start = tl.load(CU + expert)
    # SM100 blockscaled GEMM aligns each expert to a separate 128-row scale tile.
    pm = (start // 128 + expert) * 128 + row - start
    group = tl.arange(0, SCALE_WIDTH)
    sf = tl.load(record + CODE_BYTES + group, (group < K // SF_VEC) & (slot >= 0), 0)
    tiles: tl.constexpr = tl.cdiv(K // SF_VEC, 4)
    # Zero the final scale atom's padding when the last K tile is partial.
    tl.store(S + scale_offset(pm, group, tiles), sf, group < tiles * 4)
    if SF_VEC == 16:
        outer = tl.load(
            (record + STRIDE - 4).to(tl.pointer_type(tl.float32)), slot >= 0, 0
        )
        tl.store(OUTER + row, outer * tl.load(EXPERT_OUTER + expert))
    if LOW_WIDTH:
        # The source rank published the shared gate/up LoRA-A features once per token.
        low = (peer_base + LOW_BASE_BYTES).to(tl.pointer_type(tl.bfloat16))
        for tile in range(tl.cdiv(LOW_WIDTH, LOW_TILE)):
            idx = tile * LOW_TILE + tl.arange(0, LOW_TILE)
            value = tl.load(
                low + token * LOW_WIDTH + idx, (idx < LOW_WIDTH) & (slot >= 0), 0
            )
            tl.store(LOW + row.to(tl.int64) * LOW_WIDTH + idx, value, idx < LOW_WIDTH)


def _stage(
    source: torch.Tensor,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    pointers: torch.Tensor,
    topk: int,
    local_low: torch.Tensor | None = None,
    low_offset: int = 0,
    *,
    local: bool = False,
) -> PackedRows:
    m = source.numel()
    e, _, k = bank.shape
    codes, sf_vec, stride = record_layout(k, bank.activation_format)
    # Keep source records compact and zero-pad W4A8 codes during the gather.
    out_bytes = (
        bank.forward_operand.shape[1]
        if bank.activation_format == DType.MXFP8
        else codes
    )
    q = torch.empty((m, out_bytes), device=source.device, dtype=torch.uint8)
    scales = torch.empty(
        (1, triton.cdiv(m, 128) + e - 1, triton.cdiv(k // sf_vec, 4), 32, 4, 4),
        device=source.device,
        dtype=torch.uint8,
    )
    outer = (
        torch.empty(m, device=source.device, dtype=torch.float32)
        if bank.weight_format == DType.NVFP4
        else None
    )
    lora_width = 0 if local_low is None else local_low.size(1)
    _gather_packed[(m,)](
        pointers,
        source,
        cu,
        bank.expert_scales,
        q,
        scales,
        outer,
        k,
        topk,
        codes,
        out_bytes,
        stride,
        sf_vec,
        e,
        next_power_of_2(e),
        next_power_of_2(out_bytes),
        max(4, next_power_of_2(k // sf_vec)),
        local_low,
        lora_width,
        min(2048, next_power_of_2(max(1, lora_width))),
        low_offset,
        local,
        num_warps=2 if sf_vec == 32 and not local and not lora_width else 4,
    )
    sf_dtype = torch.float8_e8m0fnu if outer is None else torch.float8_e4m3fn
    dtype = (
        torch.float8_e4m3fn
        if bank.activation_format == DType.MXFP8
        else bank.forward_operand.qdata.dtype
    )
    return q.view(dtype), scales.view(sf_dtype), outer


def local_gate_up(
    x: torch.Tensor,
    order: torch.Tensor,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    topk: int,
) -> torch.Tensor:
    """Encode once per token and gather compressed rows in expert order."""
    records = pack_source_rows(x, bank.activation_format)
    operands = _stage(order, cu, bank, records, topk, local=True)
    out = x.new_empty((order.numel(), bank.shape[1]))
    project_rows(operands, bank.forward_operand, cu, out)
    return out


def project_mxfp8_waves(
    x: torch.Tensor,
    bank: NativePeerWeight,
    waves: GateWaves,
    cast_rows: Callable[
        [torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ],
) -> torch.Tensor:
    def project(rows: torch.Tensor, local: torch.Tensor, out: torch.Tensor) -> None:
        q, scales = cast_rows(rows, local)
        project_rows(
            (q, scales, None), bank.forward_operand, local, out, chunk_rows=rows.size(0)
        )

    return project_waves(x, bank.shape[1], waves, project)


@torch.no_grad()
def gather_gate_up(
    source: torch.Tensor,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    route: PeerPlan,
    topk: int,
    *,
    local_low: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    gather_stream: torch.cuda.Stream | None = None,
    chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS,
) -> torch.Tensor:
    """Gather source-owned records into QuACK operands and multiply on the caller stream.

    If a gather stream is supplied, W13 consumes each completed row chunk on the caller
    stream while the gather stream stages later chunks. Pass a BF16 [rows, 2*rank]
    output to gather both shared LoRA-A projections with the packed records.
    """
    e, n, k = bank.shape
    if (
        not source.is_cuda
        or source.ndim != 1
        or source.dtype != torch.int64
        or cu.shape != (e + 1,)
        or cu.dtype != torch.int32
        or bank.device != source.device
        or cu.device != source.device
        or not source.is_contiguous()
        or not cu.is_contiguous()
        or topk < 1
        or (chunk_rows is not None and chunk_rows < 1)
        or (gather_stream is not None and gather_stream.device != source.device)
        or k % 32
    ):
        raise ValueError("invalid block-scaled gate/up routes, expert bank or offsets")
    if bias is not None and (
        bias.shape != (e, n)
        or bias.device != source.device
        or bias.dtype != torch.bfloat16
        or bias.requires_grad
        or not bias.is_contiguous()
    ):
        raise ValueError(
            "expected frozen contiguous BF16 gate/up bias [experts, channels]"
        )
    if local_low is not None and (
        local_low.ndim != 2
        or local_low.size(0) != source.numel()
        or local_low.size(1) < 1
        or local_low.dtype != torch.bfloat16
        or local_low.device != source.device
        or not local_low.is_contiguous()
    ):
        raise ValueError(
            "expected a contiguous BF16 row matrix for gathered LoRA features"
        )
    low_offset = (
        0 if local_low is None else route.max_rows * k * local_low.element_size()
    )
    out = torch.empty((source.numel(), n), device=source.device, dtype=torch.bfloat16)
    m = source.numel()
    if not m:
        return out

    def gather(rows: slice, local: torch.Tensor) -> PackedRows:
        return _stage(
            source[rows],
            local,
            bank,
            route.pointers,
            topk,
            None if local_low is None else local_low[rows],
            low_offset,
        )

    with torch.cuda.device(source.device):
        if gather_stream is None or chunk_rows is None or m <= chunk_rows:
            project_rows(
                gather(slice(None), cu), bank.forward_operand, cu, out, bias=bias
            )
            return out

        consumer = torch.cuda.current_stream(source.device)
        for wave, operands in stage_waves(cu, m, chunk_rows, gather_stream, gather):
            consumer.wait_event(wave.ready)
            project_rows(
                operands,
                bank.forward_operand,
                wave.cu,
                out[wave.rows],
                chunk_rows=chunk_rows,
                bias=bias,
            )
            for tensor in operands:
                if tensor is not None:
                    tensor.record_stream(consumer)
    return out
