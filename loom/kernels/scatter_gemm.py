"""Blackwell BF16 grouped projection into uniquely addressed destination rows."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32
from cutlass.cute.nvgpu import cpasync
from quack.copy_utils import get_tma_desc_addr
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import ColVecLoad, TileStore
from quack.gemm_base import GemmBase
from quack.varlen_utils import VarlenManager
from torch import Tensor

from .cute_moe import _config


class _ScatterTile(TileStore):
    def __init__(self, capacity: int) -> None:
        super().__init__("dest")
        self.capacity = capacity

    def config_key(self) -> tuple[object, ...]:
        return (*super().config_key(), self.capacity)

    def to_params(self, gemm: GemmBase, args: tuple) -> dict[str, object]:
        params = super().to_params(gemm, args)
        staged = params[self._smem_layout_key()]
        epi = cute.shape(params[self._epi_tile_key()])
        width = cute.size(epi, mode=[1])
        # One bounding box spans one row; scatter4 supplies four absolute row
        # coordinates to the TMA instruction. Keep the epilogue's shared swizzle.
        box = cute.make_composed_layout(
            staged.inner, 0, cute.make_layout((1, width), stride=(width, 1))
        )
        assert self.name is not None
        view = getattr(args, self.name)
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
        descriptor = get_tma_desc_addr(getattr(params, self._tma_atom_key()))
        expert = tile_coord_mnkl[3]
        cu = varlen_manager.params.cu_seqlens_m
        assert cu is not None
        start, end = cu[expert], cu[expert + 1]
        slot = getattr(params, "dstrow")

        @cute.jit
        def write(src_idx: Int32, dst_idx: tuple[Int32, Int32]) -> None:
            row = start + tile_coord_mnkl[0] * tile_m + dst_idx[0] * rows_per_subtile
            col = tile_coord_mnkl[1] * tile_n + dst_idx[1] * cols_per_subtile
            # Load adjacent destinations across the warp. SM100 scatter4
            # discards positive out-of-bounds rows, including padding.
            destinations = []
            for i in cutlass.range_constexpr(cute.ceil_div(rows_per_subtile, 32)):
                at = row + 32 * i + tidx % 32
                dest = Int32(2147483647)
                if at < end:
                    target = slot[at]
                    if target >= 0:
                        dest = target
                destinations.append(dest)

            for group in cutlass.range_constexpr(rows_per_subtile // 4):
                # All lanes participate in the shuffles before one issues TMA.
                out = []
                for lane in cutlass.range_constexpr(4):
                    i = 4 * group + lane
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
        outputs=(_ScatterTile(capacity),), ops={"dstrow": ColVecLoad("dstrow")}
    )
    def scatter(acc: F2, dstrow: F2) -> dict[str, F2]:
        return {"dest": acc}

    return scatter


@torch.no_grad()
def scatter_project(
    rows: Tensor, bank: Tensor, cu: Tensor, slots_i32: Tensor, destination: Tensor
) -> Tensor:
    """Store each row of rows @ bank[expert].T directly into destination[slot].

    rows is BF16 [M,K], bank is BF16 [E,N,K], and int32 cu holds the E+1
    exclusive-prefix expert offsets. Nonnegative slots must be unique and in
    range. A slot of -1 skips the write. The destination is contiguous BF16
    [capacity,N], and may be a contiguous virtual mapping of peer GPU storage.
    The distributed caller owns its lifetime, synchronization and autograd.
    """
    if rows.ndim != 2 or bank.ndim != 3 or destination.ndim != 2:
        raise ValueError(
            "expected rows [M,K], bank [E,N,K] and destination [capacity,N]"
        )
    m, k = rows.shape
    e, n, bk = bank.shape
    capacity = destination.size(0)
    if (
        bk != k
        or destination.size(1) != n
        or capacity < m
        or capacity >= 2**31 - 1
        or cu.shape != (e + 1,)
        or slots_i32.shape != (m,)
        or k % 8
        or n % 8
    ):
        raise ValueError("invalid scatter GEMM offsets, widths or slot capacity")
    if (
        not rows.is_cuda
        or torch.cuda.get_device_capability(rows.device)[0] != 10
        or any(t.device != rows.device for t in (bank, cu, slots_i32, destination))
        or any(t.dtype != torch.bfloat16 for t in (rows, bank, destination))
        or any(t.dtype != torch.int32 for t in (cu, slots_i32))
        or not all(t.is_contiguous() for t in (rows, cu, slots_i32, destination))
    ):
        raise ValueError(
            "scatter GEMM needs Blackwell BF16 data and contiguous int32 indices"
        )
    if m:
        _projection(capacity)(
            rows,
            bank.mT,
            cu_seqlens_m=cu,
            dstrow=slots_i32,
            store_d=False,
            out={"dest": destination[:m]},
            config=_config(rows.device, 256, 256, 2, 1),
            tuned=False,
        )
    return destination
