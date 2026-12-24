"""Load Kimi's language model and just this EP rank's packed experts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .. import snapshot
from ..blockscaled import mxfp4_checkpoint_parts

if TYPE_CHECKING:
    from .model import KimiK3


@torch.no_grad()
def load_weights(
    model: KimiK3, directory: Path, device: torch.device, *, stage_dense: bool
) -> None:
    index = snapshot.WeightIndex(directory)
    root = "language_model.model."
    # At EP16 the decoder and local experts together exceed one GB200.
    # Leave dense layers file-backed until FSDP shards them individually.
    dense = {}
    for name in snapshot.dense_parameters(model):
        key = (
            "language_model.lm_head.weight" if name == "lm_head.weight" else root + name
        )
        stage = stage_dense and name.startswith("layers.")
        dense[key] = snapshot.ParameterTarget(
            model,
            name,
            torch.device("cpu") if stage else device,
            dtypes=(torch.bfloat16, torch.float32),
        )
    parts = {}
    for i, block in enumerate(model.decoder_layers()):
        if block.block_sparse_moe is not None:
            bank = block.block_sparse_moe.experts
            bank.to_empty(device=device)
            parts.update(
                mxfp4_checkpoint_parts(
                    bank,
                    f"{root}layers.{i}.block_sparse_moe.experts",
                    "weight_packed",
                    "weight_scale",
                )
            )
    index.load(dense | parts)
