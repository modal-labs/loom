"""Muon for hidden projections, with AdamW-matched learning rate scaling."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from itertools import batched
from typing import TypeGuard

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Replicate, Shard

from ..hardware import training_gpu_family
from .adam import adamw_defaults, step_adamw
from .base import Optimizer
from .sharding import OptimizerShard, buckets


def muon_groups(model: nn.Module, groups: list[dict]) -> list[dict]:
    """Keep embeddings, the language model head and auxiliary parameters on AdamW."""
    from ..models.moe import ExpertBank

    head = getattr(model, "lm_head", None)
    # Tied weights can also appear on a hidden projection.
    excluded = {m.weight for m in model.modules() if isinstance(m, nn.Embedding)}
    if isinstance(head, nn.Linear):
        excluded.add(head.weight)
    matrices: dict[Tensor, str] = {}
    for module in model.modules():
        if isinstance(module, nn.Linear) and module.weight not in excluded:
            matrices[module.weight] = "matrix"
        elif isinstance(module, ExpertBank):
            if hasattr(module, "gate_up_proj"):
                matrices[module.gate_up_proj] = (
                    "gate_up" if module.activation.gated else "matrix"
                )
            else:
                matrices[module.gate_proj] = matrices[module.up_proj] = "matrix"
            matrices[module.down_proj] = "matrix"

    # Preserve the distinction between dense, EP and local parameters. Group
    # order must also be stable across checkpoint resharding.
    result = []
    for group in groups:
        for kind in (None, "matrix", "gate_up"):
            params = [p for p in group["params"] if matrices.get(p) == kind]
            if params:
                result.append(dict(group, params=params, muon=kind or ""))
    return result


# First five quintics from Polar Express, Appendix A, Implementation 1.
# Fold the BF16 safety factor into p(x / 1.01). https://arxiv.org/abs/2505.16932
_POLAR_EXPRESS = tuple(
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for a, b, c in (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    )
)


def _orthogonalize(x: Tensor) -> Tensor:
    """Approximate each matrix's polar factor with Polar Express."""
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    x = x / (1.01 * norm + 1e-7)
    rows, cols = x.shape[-2:]
    # QuACK mirrors off-diagonal tiles and needs 16-byte aligned strides.
    if (
        rows >= 256
        and rows % 8 == cols % 8 == 0
        and x.dtype == torch.bfloat16
        and training_gpu_family(x.device) is not None
    ):
        from quack.gemm_interface import gemm_add, gemm_symmetric

        for a, b, c in _POLAR_EXPRESS:
            gram = gemm_symmetric(x, x.mT, tuned=False)
            poly = gemm_symmetric(gram, gram.mT, C=gram, beta=b, alpha=c, tuned=False)
            x = gemm_add(poly, x, C=x, beta=a, tuned=False)
    else:
        for a, b, c in _POLAR_EXPRESS:
            gram = x @ x.mT
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, poly, x, beta=a)
    return x.mT if tall else x


def _direction(x: Tensor, gate_up: bool) -> Tensor:
    # Each expert has its own matrix. Loom stores the gate and up projections
    # in alternating rows, which must be separated before normalization.
    if gate_up:
        gate, up = x[:, 0::2], x[:, 1::2]
        result = torch.empty_like(x)
        result[:, 0::2] = _orthogonalize(gate)
        result[:, 1::2] = _orthogonalize(up)
        return result
    return (
        _orthogonalize(x.unsqueeze(0)).squeeze(0) if x.ndim == 2 else _orthogonalize(x)
    )


# Only capture the matrix math. In particular, keep the all-to-alls and
# optimizer state out of the graph, and preserve the BF16 rounding points.
_compiled_direction = torch.compile(_direction, backend="cudagraphs", dynamic=False)


def _compute(x: Tensor, gate_up: bool) -> Tensor:
    if not x.numel():
        return x
    if x.is_cuda and not torch.cuda.is_current_stream_capturing():
        return _compiled_direction(x, gate_up)
    return _direction(x, gate_up)


def _hybrid_direction(x: Tensor, owner: DTensor, gate_up: bool) -> Tensor:
    # Hybrid FSDP can split a matrix across multiple mesh axes.
    # Gather only the BF16 Nesterov direction along axes that split a matrix.
    placements = tuple(
        Replicate() if isinstance(p, Shard) and p.dim >= owner.ndim - 2 else p
        for p in owner.placements
    )
    if placements == owner.placements:
        return _compute(x, gate_up)
    mesh = owner.device_mesh
    shape = owner.shape
    stride = owner.stride()
    partial = DTensor.from_local(
        x.contiguous(), mesh, owner.placements, shape=shape, stride=stride
    )
    whole = partial.redistribute(placements=placements).to_local()
    update = DTensor.from_local(
        _compute(whole, gate_up).contiguous(),
        mesh,
        placements,
        shape=shape,
        stride=stride,
    )
    return update.redistribute(placements=owner.placements).to_local()


def _even_rows(
    p: Tensor, shards: dict[Tensor, OptimizerShard] | None
) -> TypeGuard[DTensor]:
    return (
        isinstance(p, DTensor)
        and p.ndim == 2
        and p.placements == (Shard(0),)
        and p.size(0) % p.device_mesh.size() == 0
        and (not shards or p not in shards)
    )


def muon_buckets(
    params: list[Tensor], shards: dict[Tensor, OptimizerShard] | None
) -> Iterator[tuple[dist.ProcessGroup | None, list[Tensor]]]:
    """Group even FSDP row shards by shape for parallel orthogonalization."""
    groups = {}
    other = []
    for p in params:
        if _even_rows(p, shards):
            groups.setdefault((p.device_mesh, p.shape, p.dtype), []).append(p)
        else:
            other.append(p)
    for (mesh, _, _), matrices in groups.items():
        # At most one full matrix per rank. The stacked local shards take
        # at most the space of a single full matrix too.
        for batch in batched(matrices, mesh.size()):
            yield None, list(batch)
    yield from buckets(other, shards)


def _exchange(
    x: Tensor,
    group: dist.ProcessGroup,
    *,
    size: int,
    axis: int,
    gate_up: bool,
    start: int,
) -> tuple[Tensor, int]:
    """Send each BF16 matrix to one replica and return the update slices.

    x holds [matrices, local rows, local columns]. Rotate the first extra
    owner across shapes so small groups share the work. Even a rank without
    a complete matrix participates in both exchanges.
    """
    world = group.size()
    even = size % world == 0
    if even:
        lengths = [size // world] * world
    else:
        lengths = [
            Shard.local_shard_size_and_offset(size, world, i)[0] for i in range(world)
        ]
    # Gate/up rows alternate. Split before routing when every shard holds
    # complete pairs. If a pair straddles ranks, split on the expert owner.
    separate = gate_up and (axis == 2 or all(n % 2 == 0 for n in lengths))
    if separate:
        x = x.unflatten(1, (-1, 2)).transpose(1, 2).flatten(0, 1).contiguous()
        if axis == 1:
            lengths = [n // 2 for n in lengths]

    count, rows, cols = x.shape
    owned, extra = divmod(count, world)
    other = cols if axis == 1 else rows
    # Omit split lists when every peer sends the same number of elements.
    send = recv = None
    if extra or not even:
        counts = [owned + int((i - start) % world < extra) for i in range(world)]
        owned = counts[group.rank()]
        send = [n * rows * cols for n in counts]
        recv = [owned * n * other for n in lengths]
    parts = x.new_empty(owned * sum(lengths) * other)
    dist.all_to_all_single(parts, x.view(-1), recv, send, group)
    if owned:
        if even:
            # Source rank becomes the outer part of the split matrix axis.
            chunks = parts.view(world, owned, rows, cols).movedim(0, axis)
            whole = chunks.flatten(axis, axis + 1)
            update = _compute(whole, gate_up and not separate)
            parts = update.view_as(chunks).movedim(axis, 0).reshape(-1)
        else:
            assert recv is not None
            pieces = [
                chunk.view(owned, n, other)
                if axis == 1
                else chunk.view(owned, other, n)
                for chunk, n in zip(parts.split(recv), lengths, strict=True)
            ]
            whole = torch.cat(pieces, dim=axis)
            update = _compute(whole, gate_up and not separate)
            parts = torch.cat([v.flatten() for v in update.split(lengths, dim=axis)])

    dist.all_to_all_single(x.view(-1), parts.contiguous(), send, recv, group)
    if separate:
        x = x.unflatten(0, (-1, 2)).transpose(1, 2).flatten(1, 2)
    return x, start + count


class MuonAdamW(Optimizer):
    """Apply Muon to hidden matrices and AdamW to other full fine-tuning groups.

    Use MuonAdamWConfig.build to partition a model into these groups. Both
    update rules share the same FP32 master, offload and checkpoint machinery.
    """

    def __init__(
        self,
        groups: list[dict],
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        fused: bool = False,
        offload_optimizer_state: float = 0.0,
        shards: dict[Tensor, OptimizerShard] | None = None,
    ) -> None:
        if any(group.get("muon") not in ("", "matrix", "gate_up") for group in groups):
            raise ValueError("Expected parameter groups from MuonAdamWConfig.build")
        super().__init__(
            groups,
            adamw_defaults(
                lr=lr, weight_decay=weight_decay, fused=fused, foreach=False
            ),
            offload_optimizer_state=offload_optimizer_state,
            shards=shards,
        )

    def _buckets(
        self, group: dict, params: list[Tensor]
    ) -> Iterator[tuple[dist.ProcessGroup | None, list[Tensor]]]:
        if not group["muon"]:
            return super()._buckets(group, params)
        # Group more layers when each replica only stages a fraction of
        # the bucket. Keep the smaller limit for FSDP and host staging.
        if (
            self.shards
            and not self.offload_optimizer_state
            and all(p in self.shards and not isinstance(p, DTensor) for p in params)
        ):
            return buckets(params, self.shards, limit=1 << 30)
        return muon_buckets(params, self.shards)

    def _orthogonalize_bucket(
        self, params: list[Tensor], xs: list[Tensor], gate_up: bool
    ) -> None:
        """Orthogonalize the list of Nesterov directions in place, batching across layers."""
        groups = {}
        for i, p in enumerate(params):
            shard = self.shards.get(p) if self.shards else None
            if isinstance(p, DTensor):
                # Hybrid FSDP may split the same matrix on two mesh axes.
                if (
                    shard
                    or len(p.placements) != 1
                    or not isinstance(p.placements[0], Shard)
                ):
                    owner = self.state_parameter(p)
                    assert isinstance(owner, DTensor)
                    xs[i].copy_(_hybrid_direction(xs[i], owner, gate_up))
                    continue
                dim, group = p.placements[0].dim, p.device_mesh.get_group()
            elif shard is not None:
                dim, group = shard.dim, shard.group
            else:
                dim, group = 0, None
            if group is None or dim < p.ndim - 2:
                # Unsharded matrices and shards of whole experts. Consume the
                # graph output before the next replay can reuse its storage.
                xs[i].copy_(_compute(xs[i], gate_up))
                continue
            groups.setdefault((p.shape, dim, group), []).append(i)

        start = 0
        for (shape, dim, group), indices in groups.items():
            # Expert-major order distributes a layer's experts across owners.
            layer_axis = len(shape) - 2
            x = torch.stack([xs[i] for i in indices], dim=layer_axis)
            y, start = _exchange(
                x.flatten(0, layer_axis),
                group,
                size=shape[dim],
                axis=dim - layer_axis + 1,
                gate_up=gate_up,
                start=start,
            )
            for i, update in zip(indices, y.view_as(x).unbind(layer_axis), strict=True):
                xs[i] = update

    def _step_group(
        self,
        group: dict,
        params: list[Tensor],
        weights: list[Tensor],
        grads: list[Tensor],
        steps: list[Tensor],
        stage: Callable[[str], list[Tensor]],
    ) -> None:
        if not group["muon"]:
            return step_adamw(self, group, params, weights, grads, steps, stage)

        if self.gradient_multiplier is not None:
            torch._foreach_mul_(grads, self.gradient_multiplier)
        momenta = stage("momentum_buffer")
        torch._foreach_add_(steps, 1)
        gate_up = group["muon"] == "gate_up"
        lr, weight_decay = group["lr"], group["weight_decay"]
        torch._foreach_lerp_(momenta, grads, 1 - 0.95)
        updates = [
            g.lerp(m, 0.95).bfloat16() for g, m in zip(grads, momenta, strict=True)
        ]
        self._orthogonalize_bucket(params, updates, gate_up)
        first = params[0]
        if _even_rows(first, self.shards):
            scale = 0.2 * math.sqrt(max(first.shape))
            torch._foreach_mul_(weights, 1 - lr * weight_decay)
            torch._foreach_add_(weights, updates, alpha=-lr * scale)
            return

        for p, weight, update in zip(params, weights, updates, strict=True):
            rows, cols = p.shape[-2:]
            if gate_up:
                rows //= 2
            # Moonlight RMS matching uses the logical shape, not the local shard.
            scale = 0.2 * math.sqrt(max(rows, cols))
            weight.mul_(1 - lr * weight_decay).add_(update, alpha=-lr * scale)
