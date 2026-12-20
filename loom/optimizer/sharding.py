"""ZeRO-1 over replicas of a compute weight or an FSDP shard."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

from ..kernels.bf16_grad import accumulate_bf16
from ..kernels.rounding import RoundingKey, RoundingStream, model_rounding_key
from ..numerics import DType, ParameterNumerics


def local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@dataclass(frozen=True)
class OptimizerShard:
    """The last mesh axis splits the local compute weight for AdamW."""

    mesh: DeviceMesh
    group: dist.ProcessGroup
    dim: int
    start: int
    length: int
    rounding: RoundingKey | None
    mxfp8_gather: bool
    mxfp8_reduce: bool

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


def optimizer_shards(
    model: nn.Module,
    params: list[nn.Parameter],
    experts: set[nn.Parameter],
    policies: dict[Tensor, ParameterNumerics],
) -> dict[Tensor, OptimizerShard]:
    world = dist.group.WORLD
    if world is None or world.size() == 1:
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
            if mesh is None or mesh.size(-1) == 1:
                continue
        else:
            group = ep.replica_group if ep and p in experts else world
            if group is None or group.size() == 1:
                continue
            mesh = replica_mesh(group, p.device.type)

        # A small expert bank can have fewer experts than replicas. Split
        # projection rows instead. Pick the same dimension on uneven FSDP ranks.
        shape = list(p.shape)
        if isinstance(p, DTensor):
            placement = p.placements[-1]
            assert isinstance(placement, Shard)
            shape[placement.dim] = (
                shape[placement.dim] + mesh.size(0) - 1
            ) // mesh.size(0)
        n = mesh.size(-1)
        dim = next(
            (i for i, size in enumerate(shape) if size and size % n == 0),
            max(range(p.ndim), key=shape.__getitem__),
        )
        group = mesh.get_group("replicate")
        length, start = Shard.local_shard_size_and_offset(
            local(p).size(dim), n, group.rank()
        )
        policy = policies.get(p)
        gather = policy is not None and policy.forward_all_gather == DType.MXFP8
        reduce = policy is not None and policy.gradient_reduce_scatter == DType.MXFP8
        key = None
        if p.dtype == torch.bfloat16 or reduce:
            key = model_rounding_key(model).site(f"zero:{names[p]}")
        shards[p] = OptimizerShard(mesh, group, dim, start, length, key, gather, reduce)
    return shards


def buckets(
    params: list[Tensor], shards: dict[Tensor, OptimizerShard] | None
) -> Iterator[tuple[dist.ProcessGroup | None, list[Tensor]]]:
    """Bound staging by local bytes, or one large leaf, per group and dtype."""
    limit = 128 << 20
    if not shards:
        for bucket in torch._utils._take_tensors(params, limit):
            yield None, bucket
        return

    pending = {}
    for p in params:
        shard = shards.get(p)
        group = shard.group if shard is not None else None
        wire = (shard.mxfp8_gather, shard.mxfp8_reduce) if shard else None
        key = group, p.dtype, wire
        batch, size = pending.get(key, ([], 0))
        # The FP32 reduction can be twice as large as the compute weight.
        nbytes = local(p).numel() * 4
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


def _unpack_gradient(part: Tensor, target: Tensor, key: RoundingKey | None) -> Tensor:
    # Use the last microbatch seed with a separate stream for the replica average.
    value = part[: target.numel()].view_as(target)
    if target.dtype != torch.bfloat16:
        return value
    assert key is not None
    return accumulate_bf16(
        value, None, key.draws(value.numel(), RoundingStream.BF16_REPLICA_AVERAGE)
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
        if shards[bucket[0]].mxfp8_reduce:
            from ..fsdp_collectives import MXFP8ReduceScatter

            scatter = MXFP8ReduceScatter(
                [(w, packed.dtype, True) for w in widths], keys=keys
            )
            scatter(reduced, packed.flatten(), group, dist.ReduceOp.SUM)
        else:
            dist.reduce_scatter_single(reduced, packed.flatten(), group=group)
        # FSDP already divided by the inner group (including EP sources).
        # Plain expert gradients sum all sources within the dispatch group.
        reduced.div_(n if isinstance(bucket[0], DTensor) else dist.get_world_size())
        torch._foreach_copy_(
            targets,
            [
                _unpack_gradient(part, t, key)
                for part, t, key in zip(
                    reduced.split(widths), targets, keys, strict=True
                )
            ],
        )
        del packed, reduced


def gather_weights(
    params: list[Tensor], shards: dict[Tensor, OptimizerShard], group: dist.ProcessGroup
) -> None:
    """Restore each compute replica in place, without gathering FP32 state."""
    weights, sources = [], []
    for p in params:
        shard = shards[p]
        t = local(p).movedim(shard.dim, 0)
        if t.numel():
            weights.append(t)
            sources.append(t.narrow(0, shard.start, shard.length))
    if not weights:
        return
    n = group.size()
    widths = _widths(weights, n)
    gather = dist.all_gather_single
    if shards[params[0]].mxfp8_gather:
        from ..fsdp_collectives import MXFP8AllGather

        # Each owner sends one padded row. Keep scale blocks within a parameter.
        gather = MXFP8AllGather([(w, weights[0].dtype, True) for w in widths])
    if _direct(weights, n):
        gather(weights[0].view(-1), sources[0].view(-1), group=group)
        return
    send = weights[0].new_zeros(sum(widths))
    torch._foreach_copy_(
        [
            part[: src.numel()].view_as(src)
            for part, src in zip(send.split(widths), sources, strict=True)
        ],
        sources,
    )
    received = send.new_empty((n, send.numel()))
    gather(received.flatten(), send, group=group)
    for t, part in zip(weights, received.split(widths, dim=1), strict=True):
        rows = part.view(n, -1, *t.shape[1:])
        if t.size(0) % n == 0:
            t.unflatten(0, (n, -1)).copy_(rows)
        else:
            t.copy_(rows.flatten(0, 1)[: t.size(0)])
