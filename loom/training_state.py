"""Model, optimizer and update count for torch.distributed.checkpoint (DCP)."""

from dataclasses import dataclass

from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.optim import Optimizer


@dataclass
class TrainingState:
    """Pass {"train": TrainingState(...)} to DCP save/load on every rank."""

    model: nn.Module
    optimizer: Optimizer
    step: int = 0

    def state_dict(self) -> dict:
        # DCP canonicalizes parameter names across plain modules and DDP wrappers.
        model_state, optimizer_state = get_state_dict(self.model, self.optimizer)
        return {"model": model_state, "optimizer": optimizer_state, "step": self.step}

    def load_state_dict(self, state_dict: dict) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optimizer"],
        )
        self.step = state_dict["step"]
