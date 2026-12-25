"""Materialize only the Glimmer language model and output head from safetensors."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .. import snapshot
from .model import MuseGlimmer

if TYPE_CHECKING:
    from safetensors import safe_open


def load_weights(model: MuseGlimmer, directory: Path, device: torch.device) -> None:
    index = snapshot.WeightIndex(directory, allow_single=True)

    def read(reader: safe_open, key: str, target: Tensor) -> Tensor:
        value = reader.get_tensor(key)
        if not value.is_floating_point():
            raise ValueError(f"Invalid Muse Glimmer tensor {key}: {value.dtype}")
        return value.to(target.dtype)

    index.assign(model, device, read=read, strict=False)
