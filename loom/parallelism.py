"""Dense and expert layouts over the same set of accelerator ranks."""

from __future__ import annotations

import os
import warnings
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch.distributed as dist
    from torch import Tensor, nn

    from .engine import PackedDocuments


def expert_shards(model: nn.Module) -> set[nn.Parameter]:
    """Collect the model-provided parameters owned by this expert rank."""
    parameters = getattr(model, "expert_sharded_parameters")
    return set(parameters())


def owned_expert_range(
    total: int, parallelism: Parallelism | None
) -> tuple[int, int] | None:
    """Select the checkpoint rows owned by this rank before loading packed weights."""
    from torch import distributed as dist

    if parallelism is None or parallelism.ep == 1:
        return None
    local, remainder = divmod(total, parallelism.ep)
    if remainder:
        raise ValueError(
            f"{total} experts cannot be evenly sharded over EP{parallelism.ep}"
        )
    if not dist.is_initialized():
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            warnings.warn(
                "Building every expert on this rank because no process group "
                "exists yet. Build the model inside training_device()",
                stacklevel=2,
            )
        return None
    parallelism.validate_runtime(dist.get_world_size())
    start = (dist.get_rank() % parallelism.ep) * local
    return start, start + local


def default_ep_backend(ep: int) -> str:
    """Use direct peer communication on a supported NVLink fabric."""
    from .hardware import peer_gpu_family

    return "peer" if peer_gpu_family(ep) is not None else "torch"


class ContextLayout(StrEnum):
    """Token ownership at a layer boundary inside a context-parallel model."""

    CONTIGUOUS = "contiguous"
    ZIGZAG = "zigzag"


@runtime_checkable
class SupportsContextParallel(Protocol):
    """Custom modules can opt in to receiving per-document zigzag shards."""

    def configure_context_parallel(self) -> None: ...


@dataclass(frozen=True)
class ContextShard:
    """Local positions and global document boundaries. Start is the first owned column."""

    group: dist.ProcessGroup
    position_ids: Tensor
    packed: PackedDocuments | None
    start: int
    global_length: int
    sequence_lengths: tuple[int, ...] | None = None
    sequence_layout: ClassVar[ContextLayout] = ContextLayout.ZIGZAG

    @property
    def contiguous_lengths(self) -> tuple[int, ...]:
        """Return each rank's physical width in global token order."""
        if self.sequence_layout != ContextLayout.CONTIGUOUS:
            raise ValueError("Expected contiguous context shards")
        return self.widths

    @property
    def widths(self) -> tuple[int, ...]:
        """Number of token columns held by each rank in either layout."""
        if self.sequence_lengths is not None:
            return self.sequence_lengths
        size = self.group.size()
        width, extra = divmod(self.global_length, size)
        return (width + 1,) * extra + (width,) * (size - extra)


class ContiguousShard(ContextShard):
    """An internal sequence-ordered view for convolutions and recurrent scans."""

    sequence_layout: ClassVar[ContextLayout] = ContextLayout.CONTIGUOUS


def context_documents(
    hidden_states: Tensor, packed: PackedDocuments | None, cp: ContextShard | None
) -> PackedDocuments | None:
    """Validate packed documents against the complete context."""
    batch, local, _ = hidden_states.shape
    if cp is not None:
        if packed is not None:
            raise ValueError(
                "Pass global document boundaries in context_parallel.packed"
            )
        packed = cp.packed
        if cp.widths[cp.group.rank()] != local:
            raise ValueError("Local token count does not match the context shard")
    if packed is not None and (
        batch != 1
        or sum(packed.physical_lengths) != (cp.global_length if cp else local)
        or packed.cu_seqlens.device != hidden_states.device
    ):
        raise ValueError("Packed offsets must describe the complete sequence")
    return packed


@dataclass(frozen=True)
class ExpertParallel:
    """Token dispatch group and the ranks holding copies of this expert shard."""

    group: dist.ProcessGroup
    replica_group: dist.ProcessGroup | None


@dataclass(frozen=True, kw_only=True)
class Parallelism:
    """Three views of the same ranks, with the last axis varying fastest.

    Data uses (dp, cp), dense weights use (*, fsdp), and experts use
    (*, efsdp, ep). Only CP peers share input documents.

    - CP, EP, FSDP are independent values dividing into `num_gpus`.
    - If FSDP is greater than EP, the remaining mesh is E-FSDP.
    - Each CP group can run microbatches up to `microbatch_tokens`, limited by
      activation memory. A sequence must fit into one microbatch.
    """

    num_gpus: int = 1
    cp: int = 1
    ep: int = 1
    fsdp: int = 1

    def __post_init__(self) -> None:
        for field, degree in self.to_dict().items():
            if type(degree) is not int or degree < 1:
                raise ValueError(f"{field} must be a positive integer")
            if self.num_gpus % degree:
                raise ValueError(
                    f"{field}={degree} must divide num_gpus={self.num_gpus}"
                )
        if self.fsdp > self.ep and self.fsdp % self.ep:
            raise ValueError(
                f"ep={self.ep} must divide fsdp={self.fsdp} when fsdp > ep"
            )

    @property
    def dp(self) -> int:
        """Number of independent microbatches processed concurrently."""
        return self.num_gpus // self.cp

    @property
    def efsdp(self) -> int:
        """Expert shards per EP owner after distributing whole experts."""
        return max(1, self.fsdp // self.ep)

    @property
    def dense_replicas(self) -> int:
        return self.num_gpus // self.fsdp

    @property
    def expert_replicas(self) -> int:
        return self.num_gpus // (self.ep * self.efsdp)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def report(self) -> dict[str, int]:
        """Include derived degrees in training and benchmark metrics."""
        return self.to_dict() | {
            "dp": self.dp,
            "efsdp": self.efsdp,
            "dense_replicas": self.dense_replicas,
            "expert_replicas": self.expert_replicas,
        }

    @classmethod
    def from_dict(cls, config: dict) -> Parallelism:
        """Read a canonical config or the parallelism block from a benchmark report."""
        if not isinstance(config, dict):
            raise ValueError("parallelism must be a JSON object")
        layout = cls(
            **{f.name: config[f.name] for f in fields(cls) if f.name in config}
        )
        expected = layout.report() | {"pp": 1, "tp": 1}
        for key, value in config.items():
            if key not in expected:
                raise ValueError(f"unknown parallelism field: {key}")
            if type(value) is not int or value != expected[key]:
                raise ValueError(f"parallelism requires {key}={expected[key]}")
        return layout

    def validate_runtime(self, world_size: int | None = None) -> None:
        """Check backend support and, when supplied, the launcher's rank count."""
        if world_size is None:
            return
        if type(world_size) is not int or world_size < 1:
            raise ValueError("WORLD_SIZE must be a positive integer")
        if self.num_gpus != world_size:
            raise ValueError(
                f"parallelism requires {self.num_gpus} ranks, "
                f"but torchrun WORLD_SIZE is {world_size}"
            )

    def create_context_group(self) -> dist.ProcessGroup | None:
        """Create contiguous CP groups for each data rank. All ranks call once."""
        if self.cp == 1:
            return None
        import torch.distributed as dist

        self.validate_runtime(dist.get_world_size())
        group, _ = dist.new_subgroups(group_size=self.cp, group_desc="loom_cp")
        return group

    def configure_fsdp(self, model: nn.Module) -> None:
        """Shard the decoder and root in place after EP and before the optimizer."""
        if self.fsdp == 1:
            return
        from .fsdp import shard_model

        shard_model(model, self)

    def create_expert_groups(self) -> ExpertParallel | None:
        """Partition the world into contiguous expert groups. All ranks call together."""
        if self.ep == 1:
            return None
        import torch.distributed as dist

        self.validate_runtime(dist.get_world_size())
        if self.ep == self.num_gpus:
            assert dist.group.WORLD is not None
            return ExpertParallel(dist.group.WORLD, None)
        group, _ = dist.new_subgroups(group_size=self.ep, group_desc="loom_ep")
        copies = [
            list(range(shard, self.num_gpus, self.ep)) for shard in range(self.ep)
        ]
        replica_group, _ = dist.new_subgroups_by_enumeration(
            copies, group_desc="loom_expert_replicas"
        )
        assert isinstance(replica_group, dist.ProcessGroup)
        return ExpertParallel(group, replica_group)

    def configure_experts(
        self,
        model: nn.Module,
        *,
        backend: str = "torch",
        tokens_per_rank: int | None = None,
        expert_parallel: ExpertParallel | None = None,
    ) -> str | None:
        """Shard a supported model before constructing its optimizer, on all ranks."""
        if expert_parallel is not None and expert_parallel.group.size() != self.ep:
            raise ValueError("expert group does not match the requested EP size")
        if self.ep == 1:
            if backend != "torch":
                raise ValueError("an expert-parallel backend requires ep > 1")
            return None
        if backend not in {"torch", "peer"}:
            raise ValueError("EP backend must be torch or peer")
        if backend != "torch" and default_ep_backend(self.ep) != "peer":
            raise ValueError(
                "peer EP requires Hopper or Blackwell GPUs with mutual P2P access "
                "on one host or one NVLink fabric"
            )
        configure = getattr(model, "configure_expert_parallel", None)
        if configure is None:
            raise ValueError("this model does not implement expert parallelism")
        configure(
            expert_parallel or self.create_expert_groups(),
            backend=backend,
            tokens_per_rank=tokens_per_rank,
        )
        return backend
