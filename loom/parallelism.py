"""Dense and expert layouts over the same set of accelerator ranks."""

from dataclasses import asdict, dataclass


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

    def __post_init__(self):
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
    def from_dict(cls, config: dict) -> "Parallelism":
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
        if (self.fsdp, self.ep, self.cp) != (1, 1, 1):
            raise ValueError(
                "the current replicated DDP backend requires fsdp=1, ep=1 and cp=1"
            )
        if world_size is None:
            return
        if type(world_size) is not int or world_size < 1:
            raise ValueError("WORLD_SIZE must be a positive integer")
        if self.world_size != world_size:
            raise ValueError(
                f"parallelism requires {self.world_size} ranks, "
                f"but torchrun WORLD_SIZE is {world_size}"
            )
