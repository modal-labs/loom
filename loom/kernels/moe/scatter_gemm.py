"""Grouped expert projections with direct Hopper and Blackwell peer stores."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import cpasync
from quack.copy_utils import get_tma_desc_addr, swizzle_ptr
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import ColVecLoad, RowVecLoad, TileStore
from quack.gemm_base import GemmBase
from quack.gemm_config import default_config
from quack.varlen_utils import VarlenManager
from torch import Tensor

from ..quack import round_bf16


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


@lru_cache(maxsize=32)
def _projection(capacity: int) -> EpiMod:
    @gemm_epilogue(
        outputs=(_ScatterTile(capacity),),
        ops={"dstrow": ColVecLoad("dstrow"), "bias": RowVecLoad("bias")},
    )
    def scatter(
        acc: F2, dstrow: F2, c: F2 | None = None, bias: F2 | None = None
    ) -> dict[str, F2]:
        # Match projection -> expert bias -> adapter, with BF16 rounding at each step.
        if bias is not None:
            acc = round_bf16(acc) + bias
        if c is not None:
            acc = round_bf16(acc) + c
        return {"dest": acc}

    return scatter


@torch.no_grad()
def scatter_bf16(
    rows: Tensor,
    cu: Tensor,
    weight: Tensor,
    slots: Tensor,
    peer_tensor: Tensor,
    residual: Tensor | None = None,
    bias: Tensor | None = None,
) -> None:
    """Store expert-sorted BF16 rows @ weight.T + bias + residual directly to peer slots.

    The [E,N,K] weight may be contiguous or a transposed [E,K,N] bank.
    Offsets are an int32 prefix sum of length E+1. Each nonnegative slot
    must be unique and in range. -1 skips a row. The caller owns peer
    synchronization, storage lifetime and autograd.
    """
    if rows.ndim != 2 or weight.ndim != 3 or peer_tensor.ndim != 2:
        raise ValueError(
            "expected rows [M,K], weight [E,N,K] and peer_tensor [capacity,N]"
        )
    m, k = rows.shape
    e, n, bk = weight.shape
    capacity = peer_tensor.size(0)
    if (
        bk != k
        or peer_tensor.size(1) != n
        or not m <= capacity < 2**31 - 1
        or cu.shape != (e + 1,)
        or slots.shape != (m,)
        or k % 8
        or n % 8
        or not (weight.is_contiguous() or weight.mT.is_contiguous())
    ):
        raise ValueError("invalid scatter GEMM offsets, widths or slot capacity")
    if (
        not rows.is_cuda
        or torch.cuda.get_device_capability(rows.device)[0] not in (9, 10)
        or any(t.device != rows.device for t in (weight, cu, slots, peer_tensor))
        or any(t.dtype != torch.bfloat16 for t in (rows, weight, peer_tensor))
        or any(t.dtype != torch.int32 for t in (cu, slots))
        or not all(t.is_contiguous() for t in (rows, cu, slots, peer_tensor))
    ):
        raise ValueError(
            "scatter GEMM needs Hopper or Blackwell BF16 data and contiguous int32 indices"
        )
    if residual is not None and (
        residual.shape != (m, n)
        or residual.dtype != rows.dtype
        or residual.device != rows.device
        or not residual.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 [rows,output] residual")
    if bias is not None and (
        bias.shape != (e, n)
        or bias.dtype != rows.dtype
        or bias.requires_grad
        or bias.device != rows.device
        or not bias.is_contiguous()
    ):
        raise ValueError("expected frozen contiguous BF16 [experts,output] bias")
    if m:
        _projection(capacity)(
            rows,
            weight.mT,
            residual,
            cu_seqlens_m=cu,
            dstrow=slots,
            bias=bias,
            store_d=False,
            out={"dest": peer_tensor[:m]},
            config=default_config(rows.device),
            tuned=False,
        )


def scatter_project(
    rows: Tensor, bank: Tensor, cu: Tensor, slots_i32: Tensor, destination: Tensor
) -> Tensor:
    scatter_bf16(rows, cu, bank, slots_i32, destination)
    return destination
