"""Muon for hidden projections, with AdamW-matched learning rate scaling."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from itertools import batched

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
            gram = gemm_symmetric(x, x.mT)
            poly = gemm_symmetric(gram, gram.mT, C=gram, beta=b, alpha=c)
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


def _local_direction(x: Tensor, owner: Tensor, gate_up: bool) -> Tensor:
    if not isinstance(owner, DTensor):
        return _direction(x, gate_up)
    # EP and sharding over whole experts leave the last two axes intact.
    # Gather only the BF16 Nesterov direction along axes that split a matrix.
    placements = tuple(
        Replicate() if isinstance(p, Shard) and p.dim >= owner.ndim - 2 else p
        for p in owner.placements
    )
    if placements == owner.placements:
        return _direction(x, gate_up)
    mesh = owner.device_mesh
    shape = owner.shape
    stride = owner.stride()
    partial = DTensor.from_local(
        x.contiguous(), mesh, owner.placements, shape=shape, stride=stride
    )
    whole = partial.redistribute(placements=placements).to_local()
    update = DTensor.from_local(
        _direction(whole, gate_up).contiguous(),
        mesh,
        placements,
        shape=shape,
        stride=stride,
    )
    return update.redistribute(placements=owner.placements).to_local()


def _even_rows(p: Tensor, shards: dict[Tensor, OptimizerShard] | None) -> bool:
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
        if isinstance(p, DTensor) and _even_rows(p, shards):
            groups.setdefault((p.device_mesh, p.shape, p.dtype), []).append(p)
        else:
            other.append(p)
    for (mesh, _, _), matrices in groups.items():
        # At most one full matrix per rank. The stacked local shards take
        # at most the space of a single full matrix too.
        for batch in batched(matrices, mesh.size()):
            yield None, list(batch)
    yield from buckets(other, shards)


def _exchange(x: Tensor, group: dist.ProcessGroup) -> Tensor:
    """Send matrix i to rank i, then return its update to the original owners."""
    count, rows, cols = x.shape
    world = group.size()
    owns_matrix = group.rank() < count
    send = [1] * count + [0] * (world - count)
    recv = [int(owns_matrix)] * world
    parts = x.new_empty((sum(recv), rows, cols))
    dist.all_to_all_single(parts, x, recv, send, group)
    if owns_matrix:
        whole = parts.view(1, world * rows, cols)
        parts = _orthogonalize(whole).contiguous().view_as(parts)
    dist.all_to_all_single(x, parts, send, recv, group)
    return x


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
        if group["muon"]:
            return muon_buckets(params, self.shards)
        return super()._buckets(group, params)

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
        shards = self.shards
        torch._foreach_lerp_(momenta, grads, 1 - 0.95)
        first = params[0]
        if isinstance(first, DTensor) and _even_rows(first, shards):
            directions = torch.stack(
                [
                    grad.lerp(buf, 0.95).bfloat16()
                    for grad, buf in zip(grads, momenta, strict=True)
                ]
            )
            updates = _exchange(directions, first.device_mesh.get_group())
            scale = 0.2 * math.sqrt(max(first.shape))
            torch._foreach_mul_(weights, 1 - lr * weight_decay)
            torch._foreach_add_(weights, updates.unbind(), alpha=-lr * scale)
            return

        for p, weight, grad, buf in zip(params, weights, grads, momenta, strict=True):
            shard = shards.get(p) if shards else None
            owner = shard.parameter(p) if shard else p
            x = grad.lerp(buf, 0.95).bfloat16()
            update = _local_direction(x, owner, gate_up)
            rows, cols = p.shape[-2:]
            if gate_up:
                rows //= 2
            # Moonlight RMS matching uses the logical shape, not the local shard.
            scale = 0.2 * math.sqrt(max(rows, cols))
            weight.mul_(1 - lr * weight_decay).add_(update, alpha=-lr * scale)
