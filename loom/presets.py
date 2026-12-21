"""Inspect Loom checkpoints without importing PyTorch or downloading weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from .numerics import DType

if TYPE_CHECKING:
    import torch

    from .models.vision import ImageTower, VisionCheckpoint


@dataclass(frozen=True)
class ModelPreset:
    """Checkpoint identity and capabilities needed before loading its weights."""

    checkpoint: str
    revision: str
    tokenizer_subfolder: ClassVar[str] = ""
    weight_index: ClassVar[str] = "model.safetensors.index.json"
    custom_tokenizer: ClassVar[bool] = False
    supports_mlp_lora: ClassVar[bool] = True
    lora_expert_weights: ClassVar[DType | None] = None

    @property
    def name(self) -> str:
        """The name accepted by `build_model` for this checkpoint."""
        from .models import _NAMES_BY_CHECKPOINT

        return _NAMES_BY_CHECKPOINT[self.checkpoint]

    @property
    def max_context_length(self) -> int:
        """Maximum number of tokens in a single document."""
        raise NotImplementedError

    @property
    def num_experts(self) -> int:
        """Routed experts per MoE layer, or zero for dense models."""
        return 0

    @property
    def has_experts(self) -> bool:
        return self.num_experts > 0

    @property
    def recurrent_chunk_size(self) -> int:
        """Local token alignment that avoids recurrent CP boundary exchanges."""
        return 1

    @property
    def supports_full_finetuning(self) -> bool:
        return False

    @property
    def tokenizer_source(self) -> tuple[str, str]:
        return self.checkpoint, self.revision

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower | None:
        """Load the frozen image tower, or return None for text-only presets."""
        return None


def get_preset(name: str) -> ModelPreset:
    """Look up a Loom preset by its name or exact Hugging Face repository ID."""
    from .models import _NAMES_BY_CHECKPOINT, PRESETS

    try:
        return PRESETS[_NAMES_BY_CHECKPOINT.get(name, name)]
    except KeyError:
        raise ValueError(f"Unknown Loom preset or checkpoint {name!r}") from None
