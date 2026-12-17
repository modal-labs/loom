"""Reduce LoRA gradients in document order across balanced expert slices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..triton_utils import next_power_of_2

if TYPE_CHECKING:
    from .placement import OwnerRows, Placement
    from .replicas import ReplicaPool, _Buffer


@triton.jit
def _publish_guests(
    Grad: tl.tensor,
    X: tl.tensor,
    Out: tl.tensor,
    FirstGuest: tl.tensor,
    rows: tl.tensor,
    sg: tl.tensor,
    sx: tl.tensor,
    M: tl.constexpr,
    N: tl.constexpr,
    GM: tl.constexpr,
    XN: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = (tl.program_id(0) + tl.load(FirstGuest)).to(tl.int64)
    if row < rows:
        offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        out = Out + row * (M + N)
        if tl.program_id(1) < tl.cdiv(M, BLOCK):
            values = tl.load(Grad + row * sg + offsets * GM, offsets < M, 0)
            tl.store(out + offsets, values, offsets < M)
        else:
            col = offsets - tl.cdiv(M, BLOCK) * BLOCK
            values = tl.load(X + row * sx + col * XN, col < N, 0)
            tl.store(out + M + col, values, col < N)


@triton.jit
def _owner_dw(
    Grad: tl.tensor,
    X: tl.tensor,
    Peers: tl.tensor,
    Ends: tl.tensor,
    Prefix: tl.tensor,
    Base: tl.tensor,
    Out: tl.tensor,
    rank: tl.tensor,
    sg: tl.tensor,
    sx: tl.tensor,
    M: tl.constexpr,
    N: tl.constexpr,
    GM: tl.constexpr,
    XN: tl.constexpr,
    HOME: tl.constexpr,
    PARTS: tl.constexpr,
    DOCS: tl.constexpr,
    WORLD: tl.constexpr,
    W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    group = pid // (tl.cdiv(M, BM) * tl.cdiv(N, BN))
    m = (pid // tl.cdiv(N, BN)) % tl.cdiv(M, BM) * BM + tl.arange(0, BM)
    n = pid % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    doc = group % DOCS
    part = group // DOCS
    partial = tl.full((BM, BN), 0.0, tl.float32)
    for expert in range(part, HOME, PARTS):
        row_group = expert * DOCS + doc
        start = tl.load(Ends + row_group - 1, doc != 0, 0)
        end = tl.load(Ends + row_group)
        local_end = tl.load(Prefix + expert * WORLD + rank)
        local_start = tl.load(Prefix + expert * WORLD + rank - 1, rank > 0, 0)
        total = tl.full((BM, BN), 0.0, tl.float32)
        if (start >= local_start) & (end <= local_end):
            # Most groups have no guests. Read these contiguous rows directly.
            offset = tl.load(Base + expert * WORLD + rank)
            for k in range(start, end, BK):
                logical = k + tl.arange(0, BK)
                live = logical < end
                row = (logical + offset).to(tl.int64)
                g = Grad + row[:, None] * sg + m[None, :] * GM
                x = X + row[:, None] * sx + n[None, :] * XN
                a = tl.load(g, live[:, None] & (m[None, :] < M), 0)
                b = tl.load(x, live[:, None] & (n[None, :] < N), 0)
                total = tl.dot(tl.trans(a), b, total)
        else:
            peers = tl.arange(0, W)
            prefix = tl.load(Prefix + expert * WORLD + peers, peers < WORLD, 0x7FFFFFFF)
            # A K tile can straddle several executors. Its starting row and MMA
            # sequence depend only on this document's routes to the home expert.
            for k in range(start, end, BK):
                logical = k + tl.arange(0, BK)
                live = logical < end
                dst = tl.sum((logical[:, None] >= prefix[None, :]).to(tl.int32), 1)
                offset = tl.load(Base + expert * WORLD + dst, live, 0)
                row = (logical + offset).to(tl.int64)
                local = dst == rank
                address = tl.load(Peers + dst, live, 0) + row * (M + N) * 2
                remote_g = address.to(tl.pointer_type(tl.bfloat16))
                remote_x = remote_g + M
                g = tl.where(
                    local[:, None],
                    Grad + row[:, None] * sg + m[None, :] * GM,
                    remote_g[:, None] + m[None, :],
                )
                x = tl.where(
                    local[:, None],
                    X + row[:, None] * sx + n[None, :] * XN,
                    remote_x[:, None] + n[None, :],
                )
                a = tl.load(g, live[:, None] & (m[None, :] < M), 0)
                b = tl.load(x, live[:, None] & (n[None, :] < N), 0)
                total = tl.dot(tl.trans(a), b, total)
        # Match the per-expert BF16 adjoints before the FP32 sum.
        partial += total.to(tl.bfloat16).to(tl.float32)
    index = (group.to(tl.int64) * M + m[:, None]) * N + n[None, :]
    tl.store(Out + index, partial, (m[:, None] < M) & (n[None, :] < N))


@dataclass(frozen=True, slots=True)
class OwnerGradients:
    """Home experts read their own rows in place and pull guest rows over NVLink.

    All factors share one symmetric buffer bounded by the executor's balanced
    row count. A skewed owner needs no extra activation or gradient storage.
    """

    owner: OwnerRows
    rank: int
    scratch: _Buffer
    first_guest: Tensor
    rows: int

    @classmethod
    def prepare(
        cls,
        placement: Placement,
        pool: ReplicaPool,
        *,
        max_rows: int,
        max_width: int,
    ) -> OwnerGradients:
        owner = placement.owner
        if owner is None or max_rows < placement.rows:
            raise ValueError("expected owner routing with bounded executor rows")
        scratch = pool._reserve(
            "owner_gradients", max_rows * max_width * 2, placement.ends.device
        )
        return cls(
            owner,
            pool.group.rank(),
            scratch,
            placement.ends[owner.ends.numel() - 1],
            placement.rows,
        )

    def project(self, grad: Tensor, x: Tensor, *, shared: bool = False) -> Tensor:
        """Compute grad.T @ x per document and home expert.

        Shared down-B returns partial sums over fixed groups of experts.
        Keep enough concurrent tiles even for a single long document.
        """
        m, n = grad.size(1), x.size(1)
        scratch = self.scratch
        if (
            grad.dtype != torch.bfloat16
            or x.dtype != torch.bfloat16
            or x.size(0) != self.rows
            or grad.size(0) != self.rows
            or self.rows * (m + n) * 2 > scratch.data.nbytes
        ):
            raise ValueError("expected two BF16 factors fitting the owner workspace")
        scratch.handle.barrier()
        tile = min(1024, next_power_of_2(max(m, n)))
        _publish_guests[(self.rows, triton.cdiv(m, tile) + triton.cdiv(n, tile))](
            grad,
            x,
            scratch.data.view(torch.bfloat16),
            self.first_guest,
            self.rows,
            grad.stride(0),
            x.stride(0),
            m,
            n,
            grad.stride(1),
            x.stride(1),
            tile,
        )
        scratch.handle.barrier()
        home, docs = self.owner.ends.shape
        world = self.owner.prefix.size(1)
        bm = min(64, max(16, next_power_of_2(m)))
        bn = min(64, max(16, next_power_of_2(n)))
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        parts = min(home, triton.cdiv(1024, tiles)) if shared else home
        dtype = torch.float32 if parts < home else grad.dtype
        out = grad.new_empty((docs * parts, m, n), dtype=dtype)
        _owner_dw[(docs * parts * tiles,)](
            grad,
            x,
            scratch.pointers,
            self.owner.ends,
            self.owner.prefix,
            self.owner.base,
            out,
            self.rank,
            grad.stride(0),
            x.stride(0),
            m,
            n,
            grad.stride(1),
            x.stride(1),
            home,
            parts,
            docs,
            world,
            next_power_of_2(world),
            bm,
            bn,
            32,
        )
        return out
