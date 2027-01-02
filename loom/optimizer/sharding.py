"""ZeRO-1 over replicas of a compute weight or an FSDP shard."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

from ..block_scaled_tensor import BlockScaledTensor
from ..kernels.rounding import RoundingKey, model_rounding_key


def local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@dataclass(frozen=True)
class OptimizerShard:
    """The last mesh axis splits the local compute weight for the optimizer."""

    mesh: DeviceMesh
    group: dist.ProcessGroup
    dim: int
    start: int
    length: int
    rounding: RoundingKey | None

    def view(self, tensor: Tensor) -> Tensor:
        return local(tensor).narrow(self.dim, self.start, self.length)

    def parameter(self, param: Tensor) -> DTensor:
        # Keep global shapes in DCP, even for a short or empty final chunk.
        inner = param.placements[-1:] if isinstance(param, DTensor) else ()
        return DTensor.from_local(
            self.view(param.detach()),
            self.mesh,
            (*inner, Shard(self.dim)),
            shape=param.shape,
            stride=param.stride(),
        )


def _largest_shard_shape(p: Tensor) -> list[int]:
    """Use the same upper bound for every rank of an uneven FSDP mesh."""
    shape = list(p.shape)
    if isinstance(p, DTensor):
        for axis, placement in enumerate(p.placements):
            if isinstance(placement, Shard):
                n = p.device_mesh.size(axis)
                dim = placement.dim
                shape[dim] = (shape[dim] + n - 1) // n
    return shape


def block_shard_dims(
    shape: tuple[int, ...],
    block_shape: tuple[int, int],
    *,
    fsdp: int,
    replicas: int,
    fsdp_dim: int | None = None,
) -> tuple[int, int]:
    """Prefer whole experts, then rows, then columns at each sharding stage."""
    blocks = (1,) * (len(shape) - 2) + block_shape
    axes = range(len(shape)) if fsdp_dim is None else (fsdp_dim,)
    for i in axes:
        # Check both stages before committing to an FSDP axis. Splitting
        # columns can leave enough complete rows for the optimizer.
        shard = list(shape)
        shard[i], remainder = divmod(shard[i], fsdp)
        if remainder or not all(
            n > 0 and n % b == 0 for n, b in zip(shard, blocks, strict=True)
        ):
            continue
        for j, block in enumerate(blocks):
            if shard[j] % (replicas * block) == 0:
                return i, j
    h, w = block_shape
    raise ValueError(
        f"Cannot pack MXFP8 weight {tuple(shape)} with FSDP={fsdp} and "
        f"ZeRO-1={replicas}: each shard must contain complete {h}×{w} tiles"
    )


def optimizer_shards(
    model: nn.Module,
    params: list[nn.Parameter],
    experts: set[nn.Parameter],
    compressed: set[Tensor],
    *,
    block_shapes: dict[Tensor, tuple[int, int]] | None = None,
) -> dict[Tensor, OptimizerShard]:
    world = dist.group.WORLD
    if not block_shapes and (world is None or world.size() == 1):
        return {}
    ep = getattr(model, "expert_parallel", None)

    @cache
    def replica_mesh(group: dist.ProcessGroup, device: str) -> DeviceMesh:
        return DeviceMesh.from_group(group, device, mesh_dim_names=("replicate",))

    @cache
    def fsdp_mesh(mesh: DeviceMesh) -> DeviceMesh | None:
        root = mesh._get_root_mesh()
        if root.mesh_dim_names is None or "replicate" not in root.mesh_dim_names:
            return None
        assert mesh.mesh_dim_names is not None
        # Apply FSDP first, then partition *that shard* among its replicas.
        axis = mesh.mesh_dim_names[-1]
        grid = root["replicate", axis]
        return DeviceMesh.from_group(
            [grid.get_group(axis), grid.get_group("replicate")],
            mesh.device_type,
            grid.mesh.T,
            mesh_dim_names=(axis, "replicate"),
        )

    names = {p: name for name, p in model.named_parameters()}
    shards = {}
    for p in params:
        if not p.ndim:
            continue
        if isinstance(p, DTensor):
            mesh = fsdp_mesh(p.device_mesh)
        else:
            group = ep.replica_group if ep and p in experts else world
            mesh = (
                replica_mesh(group, p.device.type)
                if group is not None and group.size() > 1
                else None
            )

        # Validate the actual compute placement even without optimizer sharding.
        n = mesh.size(-1) if mesh is not None else 1
        dim = None
        if block_shapes and p in block_shapes:
            placement = p.placements[-1] if isinstance(p, DTensor) else None
            _, dim = block_shard_dims(
                p.shape,
                block_shapes[p],
                fsdp=p.device_mesh.size(-1) if isinstance(p, DTensor) else 1,
                replicas=n,
                fsdp_dim=placement.dim if isinstance(placement, Shard) else None,
            )
        if mesh is None or n == 1:
            continue
        if dim is None:
            # Pick the same dimension on uneven FSDP ranks.
            shape = _largest_shard_shape(p)
            dim = next(
                (i for i, size in enumerate(shape) if size and size % n == 0),
                max(range(p.ndim), key=shape.__getitem__),
            )
        group = mesh.get_group("replicate")
        length, start = Shard.local_shard_size_and_offset(
            local(p).size(dim), n, group.rank()
        )
        key = None
        if p in compressed:
            key = model_rounding_key(model).site(f"zero:{names[p]}")
        shards[p] = OptimizerShard(mesh, group, dim, start, length, key)
    return shards


def buckets(
    params: list[Tensor],
    shards: dict[Tensor, OptimizerShard] | None,
    *,
    limit: int = 128 << 20,
) -> Iterator[tuple[dist.ProcessGroup | None, list[Tensor]]]:
    """Bound staging by local bytes, or one large leaf, per group and dtype."""
    if not shards:
        for bucket in torch._utils._take_tensors(params, limit):
            yield None, bucket
        return

    pending = {}
    for p in params:
        shard = shards.get(p)
        group = shard.group if shard is not None else None
        key = group, p.dtype, shard is not None and shard.rounding is not None
        batch, size = pending.get(key, ([], 0))
        # Charge FP32 bytes. A smaller last shard must not delay a bucket
        # flush and reorder Muon collectives relative to a different dtype.
        nbytes = math.prod(_largest_shard_shape(p)) * 4
        if batch and size + nbytes > limit:
            yield group, batch
            batch, size = [], 0
        batch.append(p)
        pending[key] = batch, size + nbytes
    for (group, _, _), (batch, _) in pending.items():
        yield group, batch


def _widths(tensors: list[Tensor], n: int) -> list[int]:
    # Rank-major chunk_cat pads the last ranks to a whole number of rows.
    return [((t.size(0) + n - 1) // n) * (t.numel() // t.size(0)) for t in tensors]


def _direct(tensors: list[Tensor], n: int) -> bool:
    # Large matrices usually fill a bucket on their own. Avoid another full
    # weight or gradient buffer when their first dimension splits evenly.
    return (
        len(tensors) == 1 and tensors[0].is_contiguous() and tensors[0].size(0) % n == 0
    )


def reduce_scatter_gradients(
    params: list[Tensor],
    shards: dict[Tensor, OptimizerShard],
) -> None:
    """Reduce once after accumulation, reusing each grad's owned slice for Adam."""
    for group, bucket in buckets(params, shards):
        assert group is not None
        grads, targets, keys = [], [], []
        for p in bucket:
            assert p.grad is not None
            shard = shards[p]
            grad = local(p.grad).movedim(shard.dim, 0)
            if grad.numel():
                grads.append(grad)
                targets.append(grad.narrow(0, shard.start, shard.length))
                keys.append(shard.rounding)
        if not grads:
            continue
        n = group.size()
        packed = (
            grads[0]
            if _direct(grads, n)
            else torch._chunk_cat(grads, dim=0, num_chunks=n)
        ).float()
        reduced = packed.new_empty(packed.numel() // n)
        widths = _widths(grads, n)
        if keys[0] is not None:
            from ..fsdp_collectives import AllToAllReduceScatter

            scatter = AllToAllReduceScatter(widths, keys)
            scatter(reduced, packed.flatten(), group, dist.ReduceOp.SUM)
        else:
            dist.reduce_scatter_single(reduced, packed.flatten(), group=group)
        # FSDP already divided by the inner group (including EP sources).
        # Plain expert gradients sum all sources within the dispatch group.
        reduced.div_(n if isinstance(bucket[0], DTensor) else dist.get_world_size())
        torch._foreach_copy_(
            targets,
            [
                part[: t.numel()].view_as(t)
                for part, t in zip(reduced.split(widths), targets, strict=True)
            ],
        )
        del packed, reduced


def refresh_weights(leaves: list[Tensor], weights: list[Tensor]) -> None:
    """Write FP32 masters or saved compute values back into persistent storage."""
    dense, sources = [], []
    for leaf, weight in zip(leaves, weights, strict=True):
        if isinstance(leaf, BlockScaledTensor):
            leaf.copy_(weight)
        else:
            dense.append(leaf)
            sources.append(weight)
    if dense:
        torch._foreach_copy_(dense, sources)


def gather_weights(
    params: list[Tensor], shards: dict[Tensor, OptimizerShard], group: dist.ProcessGroup
) -> None:
    """Restore each compute replica in place, without gathering FP32 state."""
    weights, sources, codes, tiles = [], [], [], []
    for p in params:
        shard = shards[p]
        t = local(p)
        if isinstance(t, BlockScaledTensor):
            owner = shard.view(t)
            assert isinstance(owner, BlockScaledTensor)
            for part, source in zip(t.parts, owner.parts, strict=True):
                full = part.view(torch.uint8).movedim(shard.dim, 0)
                tile = source.view(torch.uint8).movedim(shard.dim, 0)
                if len(params) == 1 and shard.dim == 0:
                    # Avoid staging an entire expert bank for a single large leaf.
                    _gather([full], [tile], group)
                else:
                    codes.append(full)
                    tiles.append(tile)
        elif t.numel():
            weights.append(t.movedim(shard.dim, 0))
            sources.append(shard.view(t).movedim(shard.dim, 0))
    _gather(weights, sources, group)
    _gather(codes, tiles, group)


def _gather(
    weights: list[Tensor], sources: list[Tensor], group: dist.ProcessGroup
) -> None:
    if not weights:
        return
    n = group.size()
    if _direct(weights, n):
        dist.all_gather_single(weights[0].view(-1), sources[0].view(-1), group=group)
        return
    widths = _widths(weights, n)
    send = weights[0].new_zeros(sum(widths))
    torch._foreach_copy_(
        [
            part[: src.numel()].view_as(src)
            for part, src in zip(send.split(widths), sources, strict=True)
        ],
        sources,
    )
    received = send.new_empty((n, send.numel()))
    dist.all_gather_single(received.flatten(), send, group=group)
    for t, part in zip(weights, received.split(widths, dim=1), strict=True):
        rows = part.view(n, -1, *t.shape[1:])
        if t.size(0) % n == 0:
            t.unflatten(0, (n, -1)).copy_(rows)
        else:
            t.copy_(rows.flatten(0, 1)[: t.size(0)])
