"""Temporary expert replicas for balanced expert parallelism.

Each executor borrows from at most one other rank. Local index i on that
donor occupies slot E+i on the executor, where E is the number of home
experts. Checkpoints, optimizer state and gradients belong to the home rank.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2
from .blockscaled import NativeMXFP8Weight, NativeNVFP4Weight, _NativeWeight
from .fp8_block import FP8BlockWeight
from .inkling_quant import InklingPackedWeight
from .mxfp8_training import MXFP8TrainingWeight
from .torch_mlp import ReloadableWeight

if TYPE_CHECKING:
    from torch.distributed._symmetric_memory import _SymmetricMemory

    from ..rounding_rng import SeedGenerator
    from .cute_mlp import ExpertBank


@triton.jit
def _publish(
    X: tl.tensor,
    Out: tl.tensor,
    Ids: tl.tensor,
    Peers: tl.tensor,
    rank: tl.tensor,
    offset: tl.tensor,
    world: tl.constexpr,
    experts: tl.constexpr,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # A single read can serve multiple receivers. Remote stores go directly
    # into the corresponding expert's position in the guest half.
    # Interleave experts so writes to a hot expert's replicas overlap
    # the local copies for other experts.
    e = tl.program_id(0) % experts
    col = tl.program_id(0) // experts * BLOCK + tl.arange(0, BLOCK)
    idx = e.to(tl.int64) * width + col
    vals = tl.load(X + idx, col < width, 0)
    tl.store(Out + idx, vals, col < width)
    if tl.load(Ids + rank * experts + e) < 0:
        # The last expert may have padding even if no real rows arrived.
        tl.store(Out + experts * width + idx, 0, col < width)
    for peer in tl.range(world):
        if tl.load(Ids + peer * experts + e) == rank * experts + e:
            ptr = tl.load(Peers + peer).to(tl.pointer_type(X.dtype.element_ty))
            tl.store(tl.multiple_of(ptr, 16) + offset + idx, vals, col < width)


@triton.jit
def _reduce(
    Home: tl.tensor,
    Out: tl.tensor,
    Ids: tl.tensor,
    Peers: tl.tensor,
    rank: tl.tensor,
    world: tl.constexpr,
    experts: tl.constexpr,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    e = tl.program_id(0) % experts
    col = tl.program_id(0) // experts * BLOCK + tl.arange(0, BLOCK)
    off = e.to(tl.int64) * width + col
    value = tl.load(Home + off, col < width, 0).to(tl.float32)
    # One writer per home element, accumulating FP32 in EP rank order.
    for peer in tl.range(world):
        if tl.load(Ids + peer * experts + e) == rank * experts + e:
            ptr = tl.load(Peers + peer).to(tl.pointer_type(Home.dtype.element_ty))
            value += tl.load(tl.multiple_of(ptr, 16) + off, col < width, 0).to(
                tl.float32
            )
    tl.store(Out + off, value, col < width)


@dataclass
class _Buffer:
    data: Tensor
    handle: _SymmetricMemory
    pointers: Tensor


class ReplicaPool:
    """One peer workspace shared by serial layers on one process group.

    The gate and down operands must coexist until the end of forward. The
    adapter and bias exchanges share independent scratch with their adjoints.
    Allocate on first use since mixed layer formats change the byte layout.
    """

    def __init__(
        self, group: dist.ProcessGroup, *, rounding_rng: SeedGenerator | None = None
    ) -> None:
        self.group = group
        self.rounding_rng = rounding_rng
        self._buffers: dict[str, _Buffer] = {}
        self.generation = 0

    def buffers(self) -> tuple[_Buffer, ...]:
        """Keep the underlying peer mappings alive while a graph uses them."""
        return tuple(self._buffers.values())

    def close(self) -> None:
        self._buffers.clear()

    def reduce(self, grad: Tensor, ids: Tensor) -> Tensor:
        """Reuse the guest scratch, returning a gradient owned by the home rank."""
        home, guest = grad.chunk(2)
        home = home.contiguous()
        buf = self._reserve("parameters", guest.nbytes, guest.device)
        buf.handle.barrier()
        buf.data[: guest.nbytes].view(guest.dtype).view_as(guest).copy_(guest)
        buf.handle.barrier()
        world, experts = ids.shape
        n = home.numel() // experts
        tile = min(1024, next_power_of_2(n))
        out = torch.empty_like(home)
        _reduce[(triton.cdiv(n, tile) * experts,)](
            home, out, ids, buf.pointers, self.group.rank(), world, experts, n, tile
        )
        return out

    def _reserve(self, key: str, size: int, device: torch.device) -> _Buffer:
        import torch.distributed._symmetric_memory as symm

        buf = self._buffers.get(key)
        if buf is None or buf.data.nbytes < size:
            if buf is not None:
                # Growing the pool can unmap memory on the host. Wait for
                # every prior peer access before retiring this allocation.
                dist.barrier(group=self.group, device_ids=[buf.data.get_device()])
                del self._buffers[key], buf
                self.generation += 1
            symm.set_backend("NCCL")
            data = symm.empty(size, device=device, dtype=torch.uint8)
            handle = symm.rendezvous(data, self.group.group_name)
            if not all(handle.buffer_ptrs):
                raise RuntimeError("the EP ranks must share an NVLink fabric")
            pointers = torch.tensor(
                handle.buffer_ptrs, device=device, dtype=torch.int64
            )
            buf = _Buffer(data, handle, pointers)
            self._buffers[key] = buf
        return buf


@dataclass(frozen=True, slots=True)
class ExpertReload:
    """Rebuild the BF16 replicas for dX, keeping the original dW reduction edge."""

    pool: ReplicaPool
    ids: Tensor
    gate_up: Tensor
    down: Tensor

    @classmethod
    def for_trainable(
        cls, pool: ReplicaPool, ids: Tensor, gate_up: ExpertBank, down: ExpertBank
    ) -> ExpertReload | None:
        # Frozen and packed banks already own their backward loaders.
        if (
            isinstance(gate_up, Tensor)
            and isinstance(down, Tensor)
            and (gate_up.requires_grad or down.requires_grad)
        ):
            return cls(pool, ids, gate_up, down)
        return None

    def load(self, home: Tensor) -> Tensor:
        # This projection consumes the scratch before the next pool operation.
        replicas = _Replicas(self.ids, self.pool)
        return replicas.stage("parameters", [home])[0]


class _ReplicaCtx(FunctionCtx[Tensor]):
    pool: ReplicaPool


class _Replica(Function):
    @staticmethod
    def forward(
        ctx: _ReplicaCtx, x: Tensor, staged: Tensor, ids: Tensor, pool: ReplicaPool
    ) -> Tensor:
        ctx.pool = pool
        ctx.save_for_backward(ids)
        return staged

    @staticmethod
    def backward(ctx: _ReplicaCtx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        (ids,) = ctx.saved_tensors
        return ctx.pool.reduce(grad, ids), None, None, None


def _replica_bytes(home_bytes: int) -> int:
    """One aligned buffer for the home and guest halves."""
    return (2 * home_bytes + 255) // 256 * 256


@dataclass(slots=True)
class _Replicas:
    ids: Tensor
    pool: ReplicaPool
    grad_rng: SeedGenerator | None = None
    pending: _SymmetricMemory | None = None

    def finish(self) -> None:
        if self.pending is not None:
            self.pending.barrier()
            self.pending = None

    def stage(
        self, key: str, parts: list[Tensor], *, defer: bool = False, min_bytes: int = 0
    ) -> list[Tensor]:
        ids = self.ids
        # Share fences across codes and scale grids. Copy bytes, including
        # FP4 pairs and E8M0 scales, without any floating point conversion.
        world, experts = ids.shape
        if any(
            x.device != ids.device or x.size(0) != experts or not x.numel()
            for x in parts
        ):
            raise ValueError("expected one nonempty weight or factor per home expert")
        sizes = [_replica_bytes(x.nbytes) for x in parts]
        buf = self.pool._reserve(key, max(sum(sizes), min_bytes), ids.device)
        if self.pending is None:
            # All ranks use one stream for the whole batch. Fence prior readers
            # of every buffer before the first local or remote overwrite.
            self.pending = buf.handle
            self.pending.barrier()
        start = 0
        outputs = []
        for x, size in zip(parts, sizes, strict=True):
            # Copy a transposed view as stored, never materializing the transpose.
            transposed = x.ndim > 2 and not x.is_contiguous() and x.mT.is_contiguous()
            if transposed:
                x = x.mT
            x = x.contiguous()
            out = buf.data[start : start + 2 * x.nbytes].view(x.dtype)
            staged = out.view(2 * experts, *x.shape[1:])
            outputs.append(staged.mT if transposed else staged)
            aligned = (
                x.nbytes % (4 * experts) == 0
                and x.storage_offset() * x.element_size() % 4 == 0
            )
            dtype = torch.int32 if aligned else torch.uint8
            n = x.nbytes // experts // dtype.itemsize
            tile = min(2048, next_power_of_2(n))
            _publish[(triton.cdiv(n, tile) * experts,)](
                x.view(torch.uint8).reshape(-1).view(dtype),
                out.view(dtype),
                ids,
                buf.pointers,
                self.pool.group.rank(),
                (start + x.nbytes) // dtype.itemsize,
                world,
                experts,
                n,
                tile,
            )
            start += size
        if not defer:
            self.finish()
        return outputs

    def parameters(self, parts: list[Tensor], *, borrow: bool = False) -> list[Tensor]:
        # Native forward operands and these parameters occupy disjoint bytes.
        # Complete all their peer writes before cloning even the first bias.
        staged = self.stage("parameters", parts, defer=True) if parts else []
        self.finish()
        # Only a projection that reloads for backward may borrow a view.
        # Biases and adapter factors can outlive the next use of the pool.
        return [
            _Replica.apply(x, y if borrow else y.clone(), self.ids, self.pool)
            for x, y in zip(parts, staged, strict=True)
        ]

    def native(
        self, key: str, bank: _NativeWeight, *, backward: bool = False
    ) -> _NativeWeight:
        operand = bank.forward_operand
        parts = [operand.qdata.mT, operand.scale]
        if bank.expert_scales is not None:
            parts.append(bank.expert_scales)
        min_bytes = 0
        sr = isinstance(bank, NativeNVFP4Weight) and bank.adjoint_mode == "dynamic-sr"
        if sr:
            experts = bank.shape[0]
            if backward:
                # Publish the owner's seed and starting block with each packed
                # expert. Each executor can now reproduce the same transpose.
                draws = bank.reserve_adjoint_rounding(self.pool.rounding_rng)
                state = draws.device_state(draws.num_values, bank.device)
                parts.append(state.expand(experts, 2))
            else:
                # Leave room for backward without growing a captured buffer.
                min_bytes = sum(_replica_bytes(x.nbytes) for x in parts)
                min_bytes += _replica_bytes(16 * experts)
        adjoint = bank.cached_adjoint if backward else None
        if adjoint is not None:
            # Only the peer down projection may replay its forward GEMM
            # to recover router gradients. For dX alone, transfer just the
            # MXFP8 transpose and use its zero-copy view for shape metadata.
            if key == "gate":
                q, scales = self.stage(key, [adjoint.qdata.mT, adjoint.scale])
                adjoint = replace(adjoint, qdata=q.mT, scale=scales)
                return NativeMXFP8Weight(adjoint.mT, adjoint, grad_rng=self.grad_rng)
            parts.extend((adjoint.qdata.mT, adjoint.scale))
        # Forward builds only views until parameters() finishes publishing.
        # A backward reload is consumed immediately and needs its own fence.
        staged = self.stage(key, parts, defer=not backward, min_bytes=min_bytes)
        if backward and sr:
            bank = replace(bank, _replica_rounding=staged.pop())
        if adjoint is not None:
            adjoint = replace(adjoint, qdata=staged[-2].mT, scale=staged[-1])
        # Capture the owner's loader, never its transient gathered weights.
        reload = bank.for_backward()
        return replace(
            bank,
            forward_operand=replace(operand, qdata=staged[0].mT, scale=staged[1]),
            expert_scales=staged[2] if bank.expert_scales is not None else None,
            cached_adjoint=adjoint,
            # The grouped per-expert path reads the activation rounding
            # stream from the reloaded bank instead of the fused peer plan.
            grad_rng=self.grad_rng,
            reload=None
            if backward
            else lambda: self.native(key, reload(), backward=True),
        )

    def decode(
        self,
        key: str,
        bank: Tensor | ReloadableWeight | InklingPackedWeight | FP8BlockWeight,
    ) -> Tensor:
        if isinstance(bank, FP8BlockWeight):
            parts = [bank.values, bank.weight_scale_inv]
            up = bank._up
            if up is not None:
                parts.extend((up.values, up.weight_scale_inv))
            staged = self.stage(key, parts)
            if up is not None:
                up = FP8BlockWeight(*staged[2:])
            return FP8BlockWeight(*staged[:2], _up=up).dequantize()
        if isinstance(bank, InklingPackedWeight):
            parts = [bank.values, bank.block_scales]
            if bank.expert_scales is not None:
                parts.append(bank.expert_scales)
            return InklingPackedWeight(
                bank.format, *self.stage(key, parts)
            ).dequantize()
        x = bank if isinstance(bank, Tensor) else bank.dequantize()
        return self.stage(key, [x])[0]

    def weight(self, key: str, bank: ExpertBank) -> ExpertBank:
        if isinstance(bank, _NativeWeight):
            return self.native(key, bank)
        if isinstance(bank, MXFP8TrainingWeight):
            return MXFP8TrainingWeight(
                bank.master, grad_rng=bank.grad_rng, replicas=self
            )
        if isinstance(bank, Tensor) and bank.requires_grad:
            return self.parameters([bank])[0]
        e, n, k = bank.shape
        return ReloadableWeight(
            torch.Size((2 * e, n, k)), bank.device, lambda: self.decode(key, bank)
        )


def _pack_lora(factors: tuple[Tensor, ...]) -> Tensor:
    # Gate B always has an expert axis. Pack all factors with that axis in
    # one expert-major exchange, even when hidden and intermediate widths differ.
    ndim = factors[1].ndim

    def pack(x: Tensor) -> Tensor:
        flat = x.flatten(-2)
        return flat.transpose(0, 1) if ndim == 4 else flat

    return torch.cat([pack(x) for x in factors if x.ndim == ndim], dim=-1)


def _unpack_lora(factors: tuple[Tensor, ...], stacked: Tensor) -> tuple[Tensor, ...]:
    ndim = factors[1].ndim
    if ndim == 4:
        stacked = stacked.transpose(0, 1)
    widths = [x.size(-2) * x.size(-1) for x in factors if x.ndim == ndim]
    parts = iter(stacked.split(widths, dim=-1))
    return tuple(
        next(parts).contiguous().unflatten(-1, x.shape[-2:]) if x.ndim == ndim else x
        for x in factors
    )


def replicate_experts(
    replica_ids: Tensor,
    pool: ReplicaPool,
    gate_up: ExpertBank,
    down: ExpertBank,
    gate_up_bias: Tensor | None,
    down_bias: Tensor | None,
    lora: tuple[Tensor, ...] | None,
    *,
    reload: ExpertReload | None = None,
    grad_rng: SeedGenerator | None = None,
) -> tuple[
    ExpertBank, ExpertBank, Tensor | None, Tensor | None, tuple[Tensor, ...] | None
]:
    """Add a temporary guest bank according to the same placement on every rank."""
    if replica_ids.dtype != torch.int64 or replica_ids.shape != (
        pool.group.size(),
        gate_up.shape[0],
    ):
        raise ValueError("expected a placement per local expert and EP rank")
    replicas = _Replicas(replica_ids.contiguous(), pool, grad_rng=grad_rng)
    if reload is None:
        gate_up = replicas.weight("gate", gate_up)
        down = replicas.weight("down", down)
    parts = [x for x in (gate_up_bias, down_bias) if x is not None]
    if lora is not None:
        parts.append(_pack_lora(lora))
    params = iter(replicas.parameters(parts))
    if reload is not None:
        # Stage both projections last so the two views stay valid through forward.
        gate_up, down = replicas.parameters([reload.gate_up, reload.down], borrow=True)
    return (
        gate_up,
        down,
        next(params) if gate_up_bias is not None else None,
        next(params) if down_bias is not None else None,
        _unpack_lora(lora, next(params)) if lora is not None else None,
    )
