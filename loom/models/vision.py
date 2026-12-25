"""Read frozen image encoders independently of decoder sharding and LoRA."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from .snapshot import WeightIndex

if TYPE_CHECKING:
    from transformers import PretrainedConfig

type ExpandPlaceholder = Callable[[int], Tensor]


@dataclass(frozen=True)
class ImageTower:
    """A frozen encoder and its decoder's placeholder token."""

    image_token_id: int
    encode: Callable[[Tensor, ExpandPlaceholder], tuple[Tensor, ImageFeatures]]

    @classmethod
    def from_features(
        cls, image_token_id: int, project: Callable[[Tensor], Tensor]
    ) -> ImageTower:
        """Use ordinary token positions for projected rows."""

        def encode(
            rgb: Tensor, expand: ExpandPlaceholder
        ) -> tuple[Tensor, ImageFeatures]:
            features = project(rgb)
            ids = expand(len(features))
            return ids, ImageFeatures.from_tokens(ids, features, image_token_id)

        return cls(image_token_id, encode)


class VisionCheckpoint:
    """View the vision weights in a pinned preset or a local training snapshot."""

    def __init__(self, name: str, directory: str | Path | None = None) -> None:
        from .factory import PRESETS

        if name not in PRESETS:
            raise ValueError(f"Unknown model {name!r}")
        self.preset = PRESETS[name]
        self.directory = Path(directory) if directory is not None else None

    def path(self, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid checkpoint file {filename!r}")
        if self.directory is not None:
            return self.directory / filename
        return Path(
            hf_hub_download(
                self.preset.checkpoint, filename, revision=self.preset.revision
            )
        )

    @cached_property
    def config(self) -> dict:
        return json.loads(self.path("config.json").read_text())

    @cached_property
    def index(self) -> WeightIndex:
        # A standalone encoder only needs the shards containing vision tensors.
        return WeightIndex(self.path, index_name=self.preset.weight_index)

    def _load(
        self, keys: Iterable[str], device: torch.device | str
    ) -> dict[str, Tensor]:
        return {
            key: reader.get_tensor(key).to(device=device, dtype=torch.bfloat16)
            for reader, names in self.index.shards(keys)
            for key in names
        }

    def load_prefixes(self, device: torch.device, *prefixes: str) -> dict[str, Tensor]:
        names = self.index.weight_map
        assert names is not None
        return self._load((k for k in names if k.startswith(prefixes)), device)

    def load_module(
        self, tower: nn.Module, device: torch.device | str, prefix: str
    ) -> None:
        state = self._load((prefix + k for k in tower.state_dict()), device)
        tower.load_state_dict(
            {k.removeprefix(prefix): v for k, v in state.items()}, assign=True
        )
        tower.to(device).eval().requires_grad_(False)

    def visual(
        self, device: torch.device | str, config: PretrainedConfig | None = None
    ) -> nn.Module:
        """Load the Hugging Face model.visual tower without constructing the decoder."""
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModel

        if config is None:
            config = AutoConfig.from_pretrained(
                str(self.path("config.json")), local_files_only=True
            ).vision_config
        # Rotary buffers are nonpersistent and must keep their FP32 initialization.
        with init_empty_weights(include_buffers=False):
            tower = AutoModel.from_config(config)
        self.load_module(tower, device, "model.visual.")
        return tower


def image_positions(mask: Tensor, grid: Tensor, merge: int) -> tuple[Tensor, Tensor]:
    """Construct interleaved M-RoPE coordinates in original document order."""
    spans = F.pad(mask, (1, 1)).diff().nonzero().view(-1, 2).tolist()
    if len(spans) != len(grid):
        raise ValueError("Expected one image token span per image grid")
    positions = torch.arange(mask.numel(), device=mask.device).repeat(3, 1)
    cursor = delta = 0
    for (start, end), (t, h, w) in zip(spans, grid.tolist(), strict=True):
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError(
                "Expected a still image grid divisible by the spatial merge size"
            )
        rows, cols = h // merge, w // merge
        if end - start != rows * cols:
            raise ValueError("Image token count does not match the merged grid")
        positions[:, cursor:start] -= delta
        patch = torch.arange(end - start, device=mask.device)
        positions[:, start:end] = (
            start
            - delta
            + torch.stack((torch.zeros_like(patch), patch // cols, patch % cols))
        )
        # Text resumes one position beyond the largest coordinate of this image.
        delta += end - start - max(rows, cols)
        cursor = end
    positions[:, cursor:] -= delta
    return mask.nonzero().flatten(), positions


def merged_patches(resized: Tensor, config: dict) -> tuple[Tensor, Tensor]:
    """Qwen and GLM expect each merge group contiguous, with repeated still frames."""
    patch, merge = config["patch_size"], config["merge_size"]
    temporal = config["temporal_patch_size"]
    _, h, w = resized.shape
    mean = (
        torch.tensor(config["image_mean"], device=resized.device)[:, None, None] * 255
    )
    std = torch.tensor(config["image_std"], device=resized.device)[:, None, None] * 255
    pixels = (resized.float() - mean) / std
    grid_h, grid_w = h // patch, w // patch
    tiles = pixels.view(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    tiles = tiles.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(-3)
    patches = tiles.expand(*tiles.shape[:-3], temporal, patch, patch)
    return patches.reshape(grid_h * grid_w, -1), torch.tensor([[1, grid_h, grid_w]])


class VisionEncoder:
    """Reusable frozen encoder for one still image per call, independent of the trainer."""

    def __init__(
        self, name: str, device: str | torch.device, directory: str | Path | None = None
    ) -> None:
        checkpoint = VisionCheckpoint(name, directory)
        self.device = torch.device(device)
        tower = checkpoint.preset.load_vision(checkpoint, self.device)
        if tower is None:
            raise ValueError(f"{name} does not support images")
        self._tower = tower
        self.image_token_id = tower.image_token_id

    @torch.no_grad()
    def encode(self, input_ids: Tensor, rgb: Tensor) -> tuple[Tensor, ImageFeatures]:
        """Expand one placeholder in [T] and bind its image rows to the document.

        Pass uint8 RGB or RGBA pixels in [C,H,W] order on CPU. The returned
        token IDs and features are on the encoder device.
        """
        if (
            input_ids.ndim != 1
            or input_ids.dtype not in (torch.int, torch.long)
            or rgb.device.type != "cpu"
            or rgb.dtype != torch.uint8
            or rgb.ndim != 3
            or rgb.size(0) not in (3, 4)
            or not rgb.numel()
        ):
            raise ValueError(
                "Expected integer IDs [T] and uint8 CPU pixels [3 or 4,H,W]"
            )
        offsets = (input_ids == self.image_token_id).nonzero().flatten()
        if offsets.numel() != 1:
            raise ValueError("Expected exactly one image placeholder")
        i = int(offsets[0])

        def expand(count: int) -> Tensor:
            return torch.cat(
                (input_ids[:i], input_ids[i : i + 1].expand(count), input_ids[i + 1 :])
            ).to(self.device)

        return self._tower.encode(rgb, expand)
