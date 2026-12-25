"""Stream Mistral consolidated shards, materializing only this rank's experts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .. import snapshot
from ..blockscaled import mxfp4_checkpoint_parts
from .checkpoint import Mistral5Preset

if TYPE_CHECKING:
    from .model import Mistral5

INDEX = Mistral5Preset.weight_index


def _checkpoint_key(name: str, blocks: tuple[tuple[int, str], ...]) -> str:
    """Dense FFNs have their own offset. Shortcut MoEs use the mixer's offset."""
    if not name.startswith("layers."):
        return "output.weight" if name == "lm_head.weight" else name
    _, layer, path = name.split(".", 2)
    index, pattern = blocks[int(layer)]
    if pattern.endswith("-") and path.startswith(("ffn_", "mlp.")):
        index += 1
        path = path.replace("mlp.", "ffn.ffn.")
    path = path.removeprefix("mlp.")
    path = path.replace("_connection.read_logit", "_connection.reader.read_logit")
    path = path.replace("_connection.write_logit", "_connection.writer.write_logit")
    path = path.replace(
        "_connection.retention_logit", "_connection.writer.discount.retention_logit"
    )
    return f"layers.{index}.{path}"


@torch.no_grad()
def load_weights(model: Mistral5, directory: Path, device: torch.device) -> None:
    from .moe import ShortcutMoE

    index = snapshot.WeightIndex(directory, index_name=INDEX)
    blocks = model.config.blocks
    # Both releases store the dense projections in BF16. Nano's extra
    # qscale_weight tensors are for requantizing those weights at inference.
    dense = {
        _checkpoint_key(name, blocks): snapshot.ParameterTarget(model, name, device)
        for name in snapshot.dense_parameters(model)
    }
    parts = {}
    for (offset, _), layer in zip(blocks, model.decoder_layers(), strict=True):
        if isinstance(layer.mlp, ShortcutMoE):
            bank = layer.mlp.experts
            bank.to_empty(device=device)
            parts.update(
                mxfp4_checkpoint_parts(
                    bank, f"layers.{offset}.experts", "weight", "weight_scale"
                )
            )

    index.load(dense | parts)
