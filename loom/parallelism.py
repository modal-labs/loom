"""Dense and expert layouts over the same set of accelerator ranks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch.distributed as dist
    from torch import Tensor, nn

    from .engine import PackedDocuments


def default_ep_backend(ep: int) -> str:
    """Use direct peer waves only for a local Blackwell group with P2P access."""
    import os

    import torch

    if ep <= 1 or torch.cuda.device_count() < ep:
        return "torch"
    world = int(os.environ.get("WORLD_SIZE", ep))
    if world > int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count())):
        return "torch"
    if world > torch.cuda.device_count() or world % ep:
        return "torch"
    for i in range(world):
        if torch.cuda.get_device_capability(i)[0] != 10:
            return "torch"
        for j in range(i // ep * ep, i):
            if not (
                torch.cuda.can_device_access_peer(i, j)
                and torch.cuda.can_device_access_peer(j, i)
            ):
                return "torch"
    return "peer"


@dataclass(frozen=True)
class ContextShard:
    """Local positions and global document boundaries. Start is the first owned column."""

    group: dist.ProcessGroup
    position_ids: Tensor
    packed: PackedDocuments | None
    start: int
    global_length: int
    sequence_lengths: tuple[int, ...] | None = None
    sequence_layout: Literal["contiguous", "zigzag"] = "contiguous"


@dataclass(frozen=True)
class ExpertParallel:
    """Token dispatch group and the ranks holding copies of this expert shard."""

    group: dist.ProcessGroup
    replica_group: dist.ProcessGroup | None


@dataclass(frozen=True)
class Parallelism:
    """DP replicas, dense FSDP shards, expert parallelism and context parallelism.

    The dense mesh has shape (dp, fsdp, cp). EP groups reuse ranks from that
    mesh. A layout describes degrees independently of backend support.
    """

    dp: int = 1
    fsdp: int = 1
    ep: int = 1
    cp: int = 1

    def __post_init__(self) -> None:
        for field, degree in self.to_dict().items():
            if type(degree) is not int or degree < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.world_size % self.ep:
            raise ValueError(
                f"ep={self.ep} must divide dense world size {self.world_size}"
            )

    @property
    def world_size(self) -> int:
        return self.dp * self.fsdp * self.cp

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config: dict) -> Parallelism:
        """Read a canonical config or the parallelism block from a benchmark report."""
        if not isinstance(config, dict):
            raise ValueError("parallelism must be a JSON object")
        values = config.copy()
        for key in ("pp", "tp"):
            unit = values.pop(key, 1)
            if type(unit) is not int or unit != 1:
                raise ValueError(f"parallelism requires {key}=1")
        if "dp_replicas" in values:
            replicas = values.pop("dp_replicas")
            if type(replicas) is not int or replicas < 1:
                raise ValueError("dp_replicas must be a positive integer")
            if values.setdefault("dp", replicas) != replicas:
                raise ValueError("dp and legacy dp_replicas disagree")
        unknown = values.keys() - {"dp", "fsdp", "ep", "cp"}
        if unknown:
            raise ValueError(
                f"unknown parallelism fields: {', '.join(sorted(unknown))}"
            )
        return cls(**values)

    def validate_runtime(self, world_size: int | None = None) -> None:
        """Check backend support and, when supplied, the launcher's rank count."""
        if self.fsdp != 1:
            raise ValueError("the current trainer requires fsdp=1")
        if world_size is None:
            return
        if type(world_size) is not int or world_size < 1:
            raise ValueError("WORLD_SIZE must be a positive integer")
        if self.world_size != world_size:
            raise ValueError(
                f"parallelism requires {self.world_size} ranks, "
                f"but torchrun WORLD_SIZE is {world_size}"
            )

    def create_context_group(self) -> dist.ProcessGroup | None:
        """Create contiguous CP groups within DP replicas. All ranks must call once."""
        if self.cp == 1:
            return None
        import torch.distributed as dist

        self.validate_runtime(dist.get_world_size())
        group, _ = dist.new_subgroups(group_size=self.cp, group_desc="loom_cp")
        return group

    def create_expert_groups(self) -> ExpertParallel | None:
        """Partition the world into contiguous expert groups. All ranks call together."""
        if self.ep == 1:
            return None
        import torch.distributed as dist

        self.validate_runtime(dist.get_world_size())
        if self.ep == self.world_size:
            return ExpertParallel(dist.group.WORLD, None)
        group, _ = dist.new_subgroups(group_size=self.ep, group_desc="loom_ep")
        copies = [
            list(range(shard, self.world_size, self.ep)) for shard in range(self.ep)
        ]
        replica_group, _ = dist.new_subgroups_by_enumeration(
            copies, group_desc="loom_expert_replicas"
        )
        return ExpertParallel(group, replica_group)

    def configure_experts(
        self,
        model: nn.Module,
        *,
        backend: str = "torch",
        tokens_per_rank: int | None = None,
    ) -> str | None:
        """Shard a supported model before constructing its optimizer, on all ranks."""
        if self.ep == 1:
            if backend != "torch":
                raise ValueError("an expert-parallel backend requires ep > 1")
            return None
        if backend not in {"torch", "peer", "nvfp4-peer"}:
            raise ValueError("EP backend must be torch or peer")
        configure = getattr(model, "configure_expert_parallel", None)
        if configure is None:
            raise ValueError("this model does not implement expert parallelism")
        configure(
            self.create_expert_groups(),
            backend=backend,
            tokens_per_rank=tokens_per_rank,
        )
        return backend
