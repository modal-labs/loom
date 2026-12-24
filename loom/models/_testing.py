"""Small fixtures shared by the model-family tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import Tensor

from loom import LoRAConfig, Microbatch
from loom.engine import PackedDocuments, prepare_microbatch
from loom.flops import FlopBatch, FlopCount
from loom.layers.context import TokenLayout

from .base import Model


def dense_weights(
    model: Model, key: Callable[[str], str] = str, fill: int = 1
) -> dict[str, Tensor]:
    return {
        key(name): torch.full(p.shape, fill, dtype=p.dtype)
        for name, p in model.named_parameters()
        if ".experts." not in name
    }


def write_snapshot(
    path: Path,
    index: str = "model.safetensors.index.json",
    /,
    **shards: dict[str, Tensor],
) -> None:
    mapping = {}
    for name, tensors in shards.items():
        file = f"{name}.safetensors"
        save_file(tensors, path / file)
        mapping.update(dict.fromkeys(tensors, file))
    (path / index).write_text(json.dumps({"weight_map": mapping}))


def frozen_numel(model: Model) -> int:
    return sum(p.numel() for p in model.parameters() if not p.requires_grad)


def check_packed_flops(model: Model, adapter: LoRAConfig, a: int, b: int) -> None:
    def work(*lengths: int) -> FlopCount:
        return model.flop_count(FlopBatch(lengths=lengths, lora=adapter))

    packed = work(a, b)
    assert packed == work(a) + work(b)
    assert packed.backward_weight > 0
    assert packed.total < work(a + b).total


def zigzag_shard(
    packed: PackedDocuments, group: dist.ProcessGroup
) -> tuple[Tensor, TokenLayout]:
    batch = Microbatch(packed.position_ids, packed=packed)
    local = prepare_microbatch(batch, group)
    return local["row_indices"][0], local["layout"]


@contextmanager
def process_group(
    rank: int, init: str, backend: str = "gloo", **options: Any
) -> Generator[dist.ProcessGroup]:
    options.setdefault("world_size", 2)
    dist.init_process_group(backend, rank=rank, init_method=init, **options)
    try:
        group = dist.group.WORLD
        assert group is not None
        yield group
    finally:
        dist.destroy_process_group()
