"""QuACK grouped projections with local or peer-addressed output rows."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
import torch
import triton
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float8E8M0FNU,
    Float32,
    Int32,
    Int64,
)
from quack.blockscaled.operand import BlockScaledOperand, legacy_format_name
from quack.copy_utils import swizzle_ptr
from quack.cute_dsl_utils import get_max_active_clusters
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import ColVecLoad, RowVecLoad, TileStore
from quack.gemm_base import GemmBase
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
from quack.varlen_utils import VarlenManager
from torch import Tensor

from loom.numerics import DType

from ...quack import named_gemm, round_bf16
from .nvlink import output_addresses

if TYPE_CHECKING:
    from .native import NativePeerPlan

PackedRows = tuple[Tensor, Tensor, Tensor | None]


class _PeerStore(TileStore):
    """Store each BF16 row at its token owner's address, eight values per lane."""

    def __init__(self) -> None:
        super().__init__("dest")

    def to_params(self, gemm: GemmBase, args: tuple) -> dict[str, object]:
        params = super().to_params(gemm, args)
        params["dest"] = getattr(args, "dest")
        return params

    def store_setup(
        self,
        gemm: GemmBase,
        params: tuple,
        smem_tensor: cute.Tensor,
        tiled_copy_r2s: cute.TiledCopy,
        tiled_copy_t2r: cute.TiledCopy,
        tile_coord_mnkl: tuple[Int32, ...],
        varlen_manager: VarlenManager,
        tidx: Int32,
    ) -> tuple[cute.TiledCopy, cute.Tensor, Callable[..., None], None]:
        tiled = self._make_tiled_copy_r2s(gemm, params, tiled_copy_r2s, tiled_copy_t2r)
        source_partition = tiled.get_slice(tidx).partition_D(smem_tensor)
        tile_m, tile_n = getattr(gemm, "cta_tile_shape_mnk")[:2]
        epi = cute.shape(getattr(params, self._epi_tile_key()))
        rows_per_subtile, cols_per_subtile = (
            cute.size(epi, mode=[0]),
            cute.size(epi, mode=[1]),
        )
        expert = tile_coord_mnkl[3]
        cu = varlen_manager.params.cu_seqlens_m
        assert cu is not None
        start, end = cu[expert], cu[expert + 1]
        first = start + tile_coord_mnkl[0] * tile_m
        pointers = getattr(params, "dstrow")
        width = getattr(params, "dest").shape[1]
        lanes = cols_per_subtile // 8
        rows_per_pass = getattr(gemm, "num_epi_warps") * 32 // lanes
        assert cols_per_subtile % 8 == 0 and rows_per_subtile % rows_per_pass == 0
        passes = rows_per_subtile // rows_per_pass
        row, j = tidx // lanes, (tidx % lanes) * 8

        # Start the pointer loads before draining the accumulators. Each lane
        # reuses the same row addresses across all column subtiles.
        @cute.jit
        def prefetch() -> tuple[Int64, ...]:
            addresses = []
            for group in cutlass.range_constexpr(cute.ceil_div(tile_m, rows_per_pass)):
                idx = first + group * rows_per_pass + row
                addr = Int64(0)
                if idx < end:
                    addr = pointers[idx]
                addresses.append(addr)
            return tuple(addresses)

        addresses = prefetch()

        @cute.jit
        def write_rows(src_idx: Int32, dst_idx: tuple[Int32, Int32]) -> None:
            col = tile_coord_mnkl[1] * tile_n + dst_idx[1] * cols_per_subtile + j
            for group in cutlass.range_constexpr(passes):
                i = group * rows_per_pass + row
                target = addresses[dst_idx[0] * passes + group]
                if target != 0 and col < width:
                    src = smem_tensor.iterator + smem_tensor.layout((i, j, src_idx))
                    dst = (
                        cute.make_ptr(BFloat16, target, cutlass.AddressSpace.gmem) + col
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            swizzle_ptr(src).align(16), cute.make_layout(8)
                        ),
                        cute.make_tensor(dst.align(16), cute.make_layout(8)),
                    )

        return tiled, source_partition, write_rows, None


class _VectorStores:
    # QuACK's synchronous epilogue calls the store on all epilogue warps
    # and fences shared memory before the next subtile can overwrite it.
    def epilogue(
        self,
        params: object,
        smem: object,
        loads: object,
        stores: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        return GemmBase.epilogue(self, params, smem, loads, None, *args, **kwargs)


class _BlackwellStores(_VectorStores):
    """Keep peer writes at 128 contiguous bytes per BF16 row with or without LoRA."""

    _tile: tuple

    @property
    def epi_tile(self) -> tuple:
        return self._tile

    @epi_tile.setter
    def epi_tile(self, tile: tuple) -> None:
        # CUTLASS defaults to 32 columns when there is no residual. Override
        # before QuACK allocates the epilogue stages and partitions the stores.
        if cute.size(tile[0]) == 128 and tile[1].stride == 1:
            tile = (tile[0], cute.make_layout(64))
        self._tile = tile


@lru_cache(maxsize=64)
def _compile(
    capability: tuple[int, int],
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    pipelined: bool,
    fmt: DType,
    b_major: str,
    activation_format: DType,
    scatter: bool,
    with_residual: bool,
    with_bias: bool,
) -> tuple[Callable[..., None], type]:
    nvfp4 = fmt == DType.NVFP4
    scaled = fmt != DType.BF16
    ops = {
        "outer": ColVecLoad("outer"),
        "bias": RowVecLoad("bias"),
        "dstrow": ColVecLoad("dstrow"),
    }
    stores = (_PeerStore(),) if scatter else ()

    @gemm_epilogue(outputs=stores, ops=ops)
    def project(
        acc: F2,
        dstrow: F2 | None = None,
        c: F2 | None = None,
        outer: F2 | None = None,
        bias: F2 | None = None,
    ) -> dict[str, F2]:
        # Match the BF16 projection, expert bias and LoRA addition in order.
        x = acc * outer if outer is not None else acc
        if bias is not None:
            x = round_bf16(x) + bias
        if c is not None:
            x = round_bf16(x) + c
        return {"dest" if dstrow is not None else "D": x}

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
        None if stores else BFloat16,
        BFloat16 if with_residual else None,
        "k",
        b_major,
        None if stores else "n",
        "n" if with_residual else None,
        varlen_m=True,
        b_kn=True,
    )
    ctx = FakeArgCtx(m, n, k, experts, True, True)
    args, vectors = [], {}
    if stores:
        args.append(("dstrow", "col"))
        vectors["dstrow"] = ops["dstrow"].host_fake_arg((Int64, 1), ctx)
        vectors["dest"] = stores[0].host_fake_arg((BFloat16, "n"), ctx)
    if with_residual:
        args.append(("c", "c"))
    if nvfp4:
        args.append(("outer", "col"))
        vectors["outer"] = ops["outer"].host_fake_arg((Float32, 1), ctx)
    if with_bias:
        args.append(("bias", "row"))
        vectors["bias"] = ops["bias"].host_fake_arg((BFloat16, 2), ctx)
    # QuACK supports ragged block scaling in the mainloop. Its public epilogue
    # frontend currently accepts the two options only in isolation.
    cls = project._mint(
        tuple(args), capability[0], False, False, (), RoundingMode.RN, (), False
    )
    suffix = "_scatter" if scatter else ""
    name = f"loom_moe_projection{suffix}_{fmt}_m{tile_m}n{tile_n}"
    if scatter:
        stores_cls = (
            _BlackwellStores
            if capability[0] == 10 and tile_n % 64 == 0
            else _VectorStores
        )
        cls = type("PeerProjection", (stores_cls, cls), {})
    arguments = cls.EpilogueArguments
    scale_dtype = Float8E4M3FN if fmt == DType.NVFP4 else Float8E8M0FNU
    fn = compile_gemm_kernel(
        named_gemm(cls, name),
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


def project(
    rows: Tensor | PackedRows,
    weight: Tensor | BlockScaledOperand,
    cu: Tensor,
    out: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    pointers: Tensor | None = None,
    chunk_rows: int | None = None,
) -> None:
    """Apply an expert bank in [E,K,N] order. Optional pointers address the output rows."""
    if isinstance(rows, Tensor):
        assert isinstance(weight, Tensor)
        q, w = rows, weight
        scales = weight_scales = outer = None
        fmt = activation = DType.BF16
    else:
        assert isinstance(weight, BlockScaledOperand)
        q, scales, outer = rows
        w, weight_scales = weight.qdata, weight.scale
        fmt = DType(legacy_format_name(weight.format))
        activation = DType.MXFP8 if q.dtype == torch.float8_e4m3fn else fmt
    m, n = q.size(0), out.size(1)
    capability = torch.cuda.get_device_capability(out.device)
    # A short final wave must reuse the full wave's GEMM. Compiling a new
    # tile on a single rank stalls all its peers at the next barrier.
    config = (
        default_config(out.device)
        if fmt == DType.BF16
        else blockscaled_default_config(chunk_rows or m, n, capability[0])
    )
    kernel, arguments = _compile(
        capability,
        config.tile_m,
        config.tile_n,
        config.cluster_m,
        chunk_rows is not None,
        fmt,
        "k" if w.stride(-2) == 1 else "n",
        activation,
        pointers is not None,
        residual is not None,
        bias is not None,
    )
    clusters = get_max_active_clusters(config.cluster_m, device_id=out.device.index)
    if chunk_rows is not None:
        # Static scheduling leaves about one eighth of the SMs for concurrent peer reads.
        clusters = max(1, clusters - triton.cdiv(clusters, 8))
    vectors = {}
    if pointers is not None:
        vectors.update(dstrow=pointers, dest=out[:m])
    if outer is not None:
        vectors["outer"] = outer
    if bias is not None:
        vectors["bias"] = bias
    kernel(
        q,
        w,
        out[:m] if pointers is None else None,
        residual,
        arguments(**vectors),
        make_scheduler_args(clusters, config.max_swizzle_size, None),
        make_varlen_args(cu, None, None),
        scales,
        weight_scales,
    )


def scatter(
    rows: Tensor | PackedRows,
    weight: Tensor | BlockScaledOperand,
    cu: Tensor,
    source: Tensor,
    plan: NativePeerPlan,
    *,
    residual: Tensor | None = None,
    bias: Tensor | None = None,
    low: Tensor | None = None,
) -> Tensor:
    """Project on the expert owner and return ordered slots on the token owner.

    Down sends the expert outputs. Gate/up backward sends input gradients
    and optionally the narrow LoRA gradients. Each route writes its own slot.
    Callers must reduce the returned view before reusing the peer buffer.
    """
    route = plan.route
    out = route.return_rows(source.numel(), plan.hidden)
    pointers = output_addresses(route, source, plan.hidden, low)
    project(rows, weight, cu, out, residual=residual, bias=bias, pointers=pointers)
    route.synchronize()
    return out[: plan.tokens * plan.topk]
