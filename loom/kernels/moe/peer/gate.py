"""Grouped gate/up GEMMs that leave room for concurrent peer transfers."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float4E2M1FN, Float8E4M3FN, Float8E8M0FNU, Float32
from quack.cute_dsl_utils import get_max_active_clusters
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import ColVecLoad, RowVecLoad
from quack.gemm_config import blockscaled_default_config, default_config
from quack.gemm_runtime.host import FakeArgCtx
from quack.gemm_tvm_ffi_utils import (
    compile_gemm_kernel,
    make_fake_gemm_tensors,
    make_fake_scheduler_args,
    make_fake_sf_tensor,
    make_fake_varlen_args,
    make_scheduler_args,
    make_varlen_args,
)
from quack.rounding import RoundingMode

from loom.numerics import DType

from ...quack import round_bf16
from ...triton_utils import next_power_of_2
from ..weights.blockscaled import NativeMXFP8Weight, NativeNVFP4Weight, NativePeerWeight
from ..weights.mxfp8_training import _scale_index
from .nvlink import PeerPlan
from .pipeline import DEFAULT_GATE_CHUNK_ROWS, GateWaves, project_waves, stage_waves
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
    tl.store(S + _scale_index(pm, group, tiles), sf, group < tiles * 4)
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


_ROW_SCALE = ColVecLoad("outer")
_EXPERT_BIAS = RowVecLoad("bias")


@gemm_epilogue(ops={"outer": _ROW_SCALE, "bias": _EXPERT_BIAS})
def _gate_output(
    acc: F2, outer: F2 | None = None, bias: F2 | None = None
) -> dict[str, F2]:
    x = acc * outer if outer is not None else acc
    if bias is not None:
        # Preserve the grouped projection's BF16 rounding before adding bias.
        x = round_bf16(x) + bias
    return {"D": x}


@lru_cache(maxsize=32)
def _compile(
    capability: tuple[int, int],
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    pipelined: bool,
    fmt: DType,
    b_major: str,
    with_bias: bool,
    activation_format: DType,
) -> tuple[Callable[..., None], type]:
    dtypes = {
        DType.BF16: BFloat16,
        DType.MXFP8: Float8E4M3FN,
        DType.MXFP4: Float4E2M1FN,
        DType.NVFP4: Float4E2M1FN,
    }
    a_dtype = dtypes[activation_format]
    a, b, d, c, m, n, k, experts = make_fake_gemm_tensors(
        a_dtype,
        dtypes[fmt],
        BFloat16,
        None,
        "k",
        b_major,
        "n",
        None,
        varlen_m=True,
        b_kn=True,
    )
    ctx = FakeArgCtx(m, n, k, experts, True, True)
    args, vectors = [], {}
    if fmt == DType.NVFP4:
        args.append(("outer", "col"))
        vectors["outer"] = _ROW_SCALE.host_fake_arg((Float32, 1), ctx)
    if with_bias:
        args.append(("bias", "row"))
        vectors["bias"] = _EXPERT_BIAS.host_fake_arg((BFloat16, 2), ctx)
    cls = _gate_output._mint(
        tuple(args), capability[0], False, False, (), RoundingMode.RN, (), False
    )
    arguments = cls.EpilogueArguments
    scale_dtype = Float8E4M3FN if fmt == DType.NVFP4 else Float8E8M0FNU
    scaled = fmt != DType.BF16
    fn = compile_gemm_kernel(
        cls,
        a_dtype,
        (tile_m, tile_n),
        (cluster_m, 1, 1),
        False,
        True,
        False,
        not pipelined,
        capability,
        a,
        b,
        d,
        c,
        arguments(**vectors),
        make_fake_scheduler_args(False, False, experts),
        make_fake_varlen_args(True, False, False, m),
        mSFA=make_fake_sf_tensor(scale_dtype, 1) if scaled else None,
        mSFB=make_fake_sf_tensor(scale_dtype, experts) if scaled else None,
        sf_vec_size=(16 if fmt == DType.NVFP4 else 32) if scaled else None,
        b_transposed=True,
    )
    return fn, arguments


_Operands = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]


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
) -> _Operands:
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
        bank.expert_scales if isinstance(bank, NativeNVFP4Weight) else None,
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
    records = pack_source_rows(
        x, bank.activation_format, ceil_scale=bank.ceil_mxfp8_scale
    )
    operands = _stage(order, cu, bank, records, topk, local=True)
    out = x.new_empty((order.numel(), bank.shape[1]))
    _gate_up(operands, cu, bank, out)
    return out


def project_mxfp8_waves(
    x: torch.Tensor,
    bank: NativeMXFP8Weight,
    waves: GateWaves,
    cast_rows: Callable[
        [torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ],
) -> torch.Tensor:
    def project(rows: torch.Tensor, local: torch.Tensor, out: torch.Tensor) -> None:
        q, scales = cast_rows(rows, local)
        _gate_up((q, scales, None), local, bank, out, chunk_rows=rows.size(0))

    return project_waves(x, bank.shape[1], waves, project)


def _gate_up(
    operands: _Operands,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    out: torch.Tensor,
    *,
    chunk_rows: int | None = None,
    bias: torch.Tensor | None = None,
) -> None:
    q, scales, outer = operands
    weight = bank.forward_operand
    gate_mm(
        q,
        weight.qdata,
        cu,
        out,
        fmt=bank.weight_format,
        activation_format=bank.activation_format,
        scales=scales,
        weight_scales=weight.scale,
        outer=outer,
        bias=bias,
        pipelined=chunk_rows is not None,
        chunk_rows=chunk_rows,
    )


def gate_mm(
    q: torch.Tensor,
    weight: torch.Tensor,
    cu: torch.Tensor,
    out: torch.Tensor,
    *,
    fmt: DType = DType.BF16,
    activation_format: DType | None = None,
    scales: torch.Tensor | None = None,
    weight_scales: torch.Tensor | None = None,
    outer: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    pipelined: bool = True,
    chunk_rows: int | None = None,
) -> None:
    capability = torch.cuda.get_device_capability(out.device)
    # A short final wave must reuse the full wave's GEMM. Compiling a new
    # tile on a single rank stalls all its peers at the next barrier.
    config = (
        default_config(out.device)
        if fmt == DType.BF16
        else blockscaled_default_config(
            chunk_rows or out.size(0), out.size(1), capability[0]
        )
    )
    kernel, arguments = _compile(
        capability,
        config.tile_m,
        config.tile_n,
        config.cluster_m,
        pipelined,
        fmt,
        "k" if weight.stride(-2) == 1 else "n",
        bias is not None,
        fmt if activation_format is None else activation_format,
    )
    clusters = get_max_active_clusters(config.cluster_m, device_id=out.device.index)
    if pipelined:
        # Static scheduling leaves about one eighth of the SMs for concurrent peer reads.
        clusters = max(1, clusters - triton.cdiv(clusters, 8))
    vectors = {}
    if outer is not None:
        vectors["outer"] = outer
    if bias is not None:
        vectors["bias"] = bias
    kernel(
        q,
        weight,
        out,
        None,
        arguments(**vectors),
        make_scheduler_args(clusters, config.max_swizzle_size, None),
        make_varlen_args(cu, None, None),
        scales,
        weight_scales,
    )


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
        (isinstance(bank, NativeNVFP4Weight) and bank.expert_scales is None)
        or not source.is_cuda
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

    def gather(rows: slice, local: torch.Tensor) -> _Operands:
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
            _gate_up(gather(slice(None), cu), cu, bank, out, bias=bias)
            return out

        consumer = torch.cuda.current_stream(source.device)
        for wave, operands in stage_waves(cu, m, chunk_rows, gather_stream, gather):
            consumer.wait_event(wave.ready)
            _gate_up(
                operands,
                wave.cu,
                bank,
                out[wave.rows],
                chunk_rows=chunk_rows,
                bias=bias,
            )
            for tensor in operands:
                if tensor is not None:
                    tensor.record_stream(consumer)
    return out
