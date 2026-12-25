"""Gather BF16 or packed inputs for gate/up and return gradients to token owners."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from loom.numerics import DType

from ...blockscaled.mx_rows import pack_mx_rows
from ...blockscaled.rows import pack_nvfp4_rows
from ...triton_utils import blocked_scale_offset, next_power_of_2
from ..routing.gather import gather_sum, sum_gradients
from ..routing.rows import ExpertRoutes
from ..weights.blockscaled import NativePeerWeight
from .nvlink import PeerPlan, gather_rows
from .pipeline import DEFAULT_GATE_CHUNK_ROWS, project_waves, stage_waves
from .projection import PackedRows, project, scatter

if TYPE_CHECKING:
    from .native import NativePeerPlan


def dispatch_bf16(
    x: Tensor,
    low: Tensor | None,
    routes: ExpertRoutes,
    cu: Tensor,
    bank: Tensor,
    bias: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Gather BF16 inputs in waves and overlap each projection with the next gather."""
    source, topk, plan = routes.source, routes.topk, routes.peer
    assert plan is not None
    route = plan.route
    if low is not None:
        main = torch.cuda.current_stream(x.device)
        main.wait_stream(plan.projection_stream)
        low.record_stream(main)
    route.stage(x, extra=low)
    rows, local_low, waves = gather_rows(
        x, low, source, topk, route, cu if plan.gate_chunk_rows else None
    )
    weight = bank.mT

    def project_chunk(chunk: Tensor, offsets: Tensor, out: Tensor) -> None:
        project(
            chunk,
            weight,
            offsets,
            out,
            bias=bias,
            chunk_rows=chunk.size(0) if waves is not None else None,
        )

    if waves is not None:
        pre = project_waves(rows, weight.size(-1), waves, project_chunk)
    else:
        pre = x.new_empty((rows.size(0), weight.size(-1)))
        project_chunk(rows, cu, pre)
    return pre, local_low if low is not None else None, rows


def record_layout(k: int, fmt: DType) -> tuple[int, int, int]:
    """Bytes of codes, values per scale, and padded byte stride per source row."""
    alignment = 32 if k < 64 else 128
    codes = k if fmt == DType.MXFP8 else k // 2
    sf_vec = 16 if fmt == DType.NVFP4 else 32
    payload = codes + k // sf_vec + (4 if fmt == DType.NVFP4 else 0)
    return codes, sf_vec, (payload + alignment - 1) // alignment * alignment


def pack_source_rows(
    x: Tensor,
    fmt: DType,
    route: PeerPlan | None = None,
    *,
    mxfp8_training: bool = False,
) -> Tensor:
    """Write local records or publish into the peer buffer's hidden-state region."""
    m, k = x.shape
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not k
        or k % 32
    ):
        raise ValueError("expected contiguous BF16 tokens with width divisible by 32")
    _, _, stride = record_layout(k, fmt)
    if route is None:
        records = x.new_empty((m, stride), dtype=torch.uint8)
    else:
        records = route.buffers[0][0].view(torch.uint8)
        if (
            records.device != x.device
            or m > route.max_rows
            or m * stride > min(records.nbytes, 2 * route.max_rows * k)
        ):
            raise ValueError("insufficient peer storage for packed source tokens")
    if not m:
        return records
    if fmt in (DType.MXFP4, DType.MXFP8):
        fp8 = fmt == DType.MXFP8
        pack_mx_rows(x, records, stride, fp8=fp8, training=fp8 and mxfp8_training)
    elif fmt == DType.NVFP4:
        pack_nvfp4_rows(x, records, stride)
    else:
        raise ValueError(f"unsupported source row format {fmt}")
    return records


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
    tl.store(S + blocked_scale_offset(pm, group, tiles), sf, group < tiles * 4)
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
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    pointers: Tensor,
    topk: int,
    local_low: Tensor | None = None,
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


def dispatch_packed(
    x: Tensor,
    low: Tensor | None,
    routes: ExpertRoutes,
    cu: Tensor,
    bank: NativePeerWeight,
    bias: Tensor | None,
    *,
    mxfp8_training: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Pack each token once and gather its expert rows locally or over NVLink."""
    source, topk, plan = routes.source, routes.topk, routes.peer
    route = plan.route if plan is not None else None
    if route is not None:
        route.synchronize()
    records = pack_source_rows(
        x.contiguous(), bank.activation_format, route, mxfp8_training=mxfp8_training
    )
    if plan is None:
        operands = _stage(source, cu, bank, records, topk, local=True)
        out = x.new_empty((source.numel(), bank.shape[1]))
        project(operands, bank.forward_operand, cu, out, bias=bias)
        return out, low

    assert route is not None
    local_low = None
    if low is not None:
        main = torch.cuda.current_stream(x.device)
        main.wait_stream(plan.projection_stream)
        low.record_stream(main)
        offset = route.max_rows * plan.hidden
        route.buffers[0][0][offset : offset + low.numel()].copy_(low.reshape(-1))
        local_low = low.new_empty((source.numel(), low.size(1)))
    route.synchronize()
    pre = gather_gate_up(
        source,
        cu,
        bank,
        route,
        plan.topk,
        local_low=local_low,
        bias=bias,
        gather_stream=plan.projection_stream,
        chunk_rows=plan.gate_chunk_rows,
    )
    return pre, local_low


@torch.no_grad()
def gather_gate_up(
    source: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    route: PeerPlan,
    topk: int,
    *,
    local_low: Tensor | None = None,
    bias: Tensor | None = None,
    gather_stream: torch.cuda.Stream | None = None,
    chunk_rows: int | None = DEFAULT_GATE_CHUNK_ROWS,
) -> Tensor:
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

    def gather(rows: slice, local: Tensor) -> PackedRows:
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
            project(gather(slice(None), cu), bank.forward_operand, cu, out, bias=bias)
            return out

        consumer = torch.cuda.current_stream(source.device)
        for wave, operands in stage_waves(cu, m, chunk_rows, gather_stream, gather):
            consumer.wait_event(wave.ready)
            project(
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


def return_gate_grad(
    grad: Tensor,
    cu: Tensor,
    source: Tensor,
    bank: Tensor | NativePeerWeight,
    plan: NativePeerPlan,
    dlow: Tensor | None = None,
    scales: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Return BF16 or frozen expert gradients, including any LoRA features."""
    if isinstance(bank, NativePeerWeight):
        inputs, adjoint = bank.adjoint_operands(
            grad if scales is None else (grad, scales), cu
        )
        out = scatter(inputs, adjoint, cu, source, plan, low=dlow)
        del inputs, adjoint
    else:
        out = scatter(grad, bank, cu, source, plan, low=dlow)
    dx = gather_sum(out, None, plan.topk)
    if dlow is None:
        return dx, None
    slots = out.size(0)
    route = plan.route
    offset = route.max_rows * plan.hidden
    low = route.buffers[0][0][offset : offset + slots * dlow.size(1)]
    return dx, sum_gradients(low.view(slots, -1), plan.topk)
