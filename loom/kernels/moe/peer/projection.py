"""QuACK grouped projections with local output or direct Hopper and Blackwell peer stores."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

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
from cutlass.cute.nvgpu import cpasync
from quack.blockscaled.operand import BlockScaledOperand, legacy_format_name
from quack.copy_utils import get_tma_desc_addr, swizzle_ptr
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

from ...quack import round_bf16

PackedRows = tuple[Tensor, Tensor, Tensor | None]


class _ScatterTile(TileStore):
    def __init__(self, capacity: int) -> None:
        super().__init__("dest")
        self.capacity = capacity

    def config_key(self) -> tuple[object, ...]:
        return (*super().config_key(), self.capacity)

    def to_params(self, gemm: GemmBase, args: tuple) -> dict[str, object]:
        params = super().to_params(gemm, args)
        assert self.name is not None
        view = getattr(args, self.name)
        if getattr(gemm, "arch") == 90:
            # Hopper stores from the shared tile via ordinary pointers.
            params[self.name] = view
            return params
        staged = params[self._smem_layout_key()]
        epi = cute.shape(params[self._epi_tile_key()])
        width = cute.size(epi, mode=[1])
        # One bounding box spans one row; scatter4 supplies four absolute row
        # coordinates to the TMA instruction. Keep the epilogue's shared swizzle.
        box = cute.make_composed_layout(
            staged.inner, 0, cute.make_layout((1, width), stride=(width, 1))
        )
        # QuACK uses the output's leading extent to type-check per-source-row
        # operands. Its logical projection and the physical slot table may have
        # different row counts. The descriptor addresses the complete table.
        table = cute.make_tensor(
            view.iterator,
            cute.make_layout((self.capacity, view.shape[1]), stride=view.stride),
        )
        atom, coords = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), table, box, box.shape
        )
        params[self._tma_atom_key()] = atom
        params[self.name] = coords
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
        slot = getattr(params, "dstrow")
        lane = tidx % 32
        first = start + tile_coord_mnkl[0] * tile_m

        @cute.jit
        def prefetch() -> tuple[Int32, ...]:
            # Reuse each warp's destinations across output-column subtiles.
            # A positive out-of-bounds coordinate suppresses scatter4 stores.
            destinations = []
            for i in cutlass.range_constexpr(cute.ceil_div(tile_m, 32)):
                at = first + i * 32 + lane
                dest = Int32(2147483647)
                if at < end:
                    target = slot[at]
                    if target >= 0:
                        dest = target
                destinations.append(dest)
            return tuple(destinations)

        destinations = prefetch()
        if getattr(gemm, "arch") == 90:
            table = getattr(params, "dest")
            # Each group of lanes copies one row from the swizzled shared
            # tile. QuACK fences and reuses this stage after the store warp.
            lanes = cols_per_subtile // 8
            rows_per_warp = 32 // lanes

            @cute.jit
            def write_rows(src_idx: Int32, dst_idx: tuple[Int32, Int32]) -> None:
                j = (lane % lanes) * 8
                col = tile_coord_mnkl[1] * tile_n + dst_idx[1] * cols_per_subtile + j
                for group in cutlass.range_constexpr(rows_per_subtile // rows_per_warp):
                    i = group * rows_per_warp + lane // lanes
                    row = dst_idx[0] * rows_per_subtile + group * rows_per_warp
                    target = cute.arch.shuffle_sync(
                        destinations[row // 32], offset=row % 32 + lane // lanes
                    )
                    if target < self.capacity and col < table.shape[1]:
                        src = smem_tensor.iterator + smem_tensor.layout((i, j, src_idx))
                        dst = table.iterator + Int64(target) * table.shape[1] + col
                        cute.autovec_copy(
                            cute.make_tensor(
                                swizzle_ptr(src).align(16), cute.make_layout(8)
                            ),
                            cute.make_tensor(dst.align(16), cute.make_layout(8)),
                        )

            return tiled, source_partition, write_rows, None

        descriptor = get_tma_desc_addr(getattr(params, self._tma_atom_key()))

        @cute.jit
        def write(src_idx: Int32, dst_idx: tuple[Int32, Int32]) -> None:
            col = tile_coord_mnkl[1] * tile_n + dst_idx[1] * cols_per_subtile

            for group in cutlass.range_constexpr(rows_per_subtile // 4):
                # All lanes participate in the shuffles before one issues TMA.
                out = []
                for idx in cutlass.range_constexpr(4):
                    i = dst_idx[0] * rows_per_subtile + 4 * group + idx
                    out.append(
                        cute.arch.shuffle_sync(destinations[i // 32], offset=i % 32)
                    )
                source = smem_tensor[None, None, src_idx].iterator + smem_tensor.layout(
                    (4 * group, 0, 0)
                )
                with cute.arch.elect_one():
                    cute.arch.inline_ptx(
                        "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group "
                        "[{$r0}, {{$r1}, {$r2}, {$r3}, {$r4}, {$r5}}], [{$r6}];",
                        read_only_args=[
                            descriptor.toint(),
                            Int32(col),
                            *out,
                            Int32(source.toint()),
                        ],
                    )

        return tiled, source_partition, write, None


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
    capacity: int | None,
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
    stores = () if capacity is None else (_ScatterTile(capacity),)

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
        vectors["dstrow"] = ops["dstrow"].host_fake_arg((Int32, 1), ctx)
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
    arguments = cls.EpilogueArguments
    scale_dtype = Float8E4M3FN if fmt == DType.NVFP4 else Float8E8M0FNU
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


def project(
    rows: Tensor | PackedRows,
    weight: Tensor | BlockScaledOperand,
    cu: Tensor,
    out: Tensor,
    *,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    slots: Tensor | None = None,
    chunk_rows: int | None = None,
    input_grad: bool = False,
) -> None:
    """Apply an expert bank in [E,K,N] order. Optional slots map rows into out."""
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
    # A 192-column tile reduces scatter4 time on large aligned MXFP8 dX banks.
    tile_n = 192 if input_grad and m >= 32768 and n % 192 == 0 else config.tile_n
    kernel, arguments = _compile(
        capability,
        config.tile_m,
        tile_n,
        config.cluster_m,
        chunk_rows is not None,
        fmt,
        "k" if w.stride(-2) == 1 else "n",
        activation,
        out.size(0) if slots is not None else None,
        residual is not None,
        bias is not None,
    )
    clusters = get_max_active_clusters(config.cluster_m, device_id=out.device.index)
    if chunk_rows is not None:
        # Static scheduling leaves about one eighth of the SMs for concurrent peer reads.
        clusters = max(1, clusters - triton.cdiv(clusters, 8))
    vectors = {}
    if slots is not None:
        vectors.update(dstrow=slots, dest=out[:m])
    if outer is not None:
        vectors["outer"] = outer
    if bias is not None:
        vectors["bias"] = bias
    kernel(
        q,
        w,
        out[:m] if slots is None else None,
        residual,
        arguments(**vectors),
        make_scheduler_args(clusters, config.max_swizzle_size, None),
        make_varlen_args(cu, None, None),
        scales,
        weight_scales,
    )
