"""Model, optimizer and update count for torch.distributed.checkpoint (DCP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch.distributed as dist

from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.optim import Optimizer


if TYPE_CHECKING:
    from .kernels.rounding_rng import RoundingGenerator


@dataclass
class TrainingState:
    """Pass {"train": TrainingState(...)} to DCP save/load on every rank."""

    model: nn.Module
    optimizer: Optimizer
    step: int = 0
    rounding_rng: RoundingGenerator | None = None

    def state_dict(self) -> dict:
        # DCP canonicalizes parameter names across plain modules and DDP wrappers.
        model_state, optimizer_state = get_state_dict(self.model, self.optimizer)
        state = {"model": model_state, "optimizer": optimizer_state, "step": self.step}
        if self.rounding_rng is not None:
            # Ragged EP ranks can consume different numbers of random blocks.
            # Save each rank's cursor under a distinct DCP key.
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            state["rounding_rng"] = {
                "world_size": world,
                str(rank): self.rounding_rng.state_dict(),
            }
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optimizer"],
        )
        self.step = state_dict["step"]
        if self.rounding_rng is not None and "rounding_rng" in state_dict:
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            rngs = state_dict["rounding_rng"]
            if rngs["world_size"] != world:
                raise ValueError(
                    "restoring per-rank rounding cursors requires the saved world size"
                )
            self.rounding_rng.load_state_dict(rngs[str(rank)])
