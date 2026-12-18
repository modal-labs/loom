"""Materialize only the Glimmer language model and output head from safetensors."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from loom.hardware import require_training_gpu

from ..snapshot import prepare_snapshot
from .checkpoint import MuseGlimmerPreset
from .model import MuseGlimmer


def load_weights(model: MuseGlimmer, directory: Path, device: torch.device) -> None:
    index = directory / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
    schema = model.state_dict()
    by_file: dict[str, list[str]] = {}
    for key in schema:
        if shards is not None and key not in shards:
            raise ValueError(f"Missing Muse Glimmer tensor {key}")
        shard = shards[key] if shards is not None else "model.safetensors"
        if not shard or Path(shard).name != shard:
            raise ValueError(f"Invalid Muse Glimmer shard name {shard}")
        by_file.setdefault(shard, []).append(key)

    state = {}
    for shard, keys in by_file.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            if missing := set(keys) - set(reader.keys()):
                raise ValueError(
                    f"Missing Muse Glimmer tensors in {shard}: {sorted(missing)}"
                )
            for key in keys:
                tensor = reader.get_tensor(key)
                expected = schema[key]
                if tensor.shape != expected.shape or not tensor.is_floating_point():
                    raise ValueError(
                        f"Invalid Muse Glimmer tensor {key}: {tensor.shape} {tensor.dtype}"
                    )
                state[key] = tensor.to(device=device, dtype=expected.dtype)
    model.load_state_dict(state, assign=True)
    model.to(device)  # The nonpersistent rotary frequencies were computed on CPU.


def build_muse_glimmer(
    preset: MuseGlimmerPreset,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    directory: Path | None,
) -> MuseGlimmer:
    if device.type != "meta":
        require_training_gpu(device)
    model = MuseGlimmer(
        preset.config(),
        device="meta" if weights == "pretrained" else device,
        dtype=dtype,
    )
    if weights == "pretrained":
        if snapshot := prepare_snapshot(model, preset, device, directory):
            load_weights(model, snapshot, device)
    return model
