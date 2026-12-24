from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from .snapshot import ParameterTarget, WeightIndex, meta_init


def test_index_checks_only_requested_keys_unless_strict(tmp_path: Path) -> None:
    file = "model.safetensors"
    save_file({k: torch.arange(4) for k in "abc"}, tmp_path / file)
    single = WeightIndex(tmp_path, allow_single=True)
    assert [keys for _, keys in single.shards()] == [["a", "b", "c"]]
    # The unrequested vision shard is deliberately absent.
    mapping = {
        "a": file,
        "c": file,
        "vision": "unavailable",
        "absent": file,
        "invalid": "../invalid",
    }
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": mapping}))
    index = WeightIndex(tmp_path)
    for reader, keys in index.shards(["c", "a"]):
        assert keys == ["a", "c"] and reader.get_slice("a")[1:3].tolist() == [1, 2]
    for name in ("invalid", "absent", "unknown"):
        with pytest.raises(ValueError, match=name):
            list(index.shards([name]))
    path.write_text(json.dumps({"weight_map": {"a": file, "c": file}}))
    with pytest.raises(ValueError, match="Unexpected tensor b"):
        list(WeightIndex(tmp_path).shards())


def test_stream_into_parameter_and_strided_view(tmp_path: Path) -> None:
    previous = torch.get_default_dtype()
    with pytest.raises(RuntimeError, match="failed"), meta_init(torch.bfloat16):
        layer = nn.Sequential(nn.Linear(3, 2, bias=False))
        assert layer.get_parameter("0.weight").is_meta
        raise RuntimeError("failed")
    assert torch.get_default_dtype() == previous
    dense = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    codes = dense.byte()
    save_file({"base": dense, "up": codes}, tmp_path / "model.safetensors")
    index = WeightIndex(tmp_path, allow_single=True)
    packed = torch.zeros(4, 3, dtype=torch.uint8)
    target = ParameterTarget(layer, "0.weight", dense.device)
    index.load({"base": target, "up": packed[1::2]})
    assert torch.equal(target.tensor, dense) and not target.tensor.requires_grad
    assert torch.equal(packed[1::2], codes) and not packed[::2].any()
    target.install(dense)
    assert target.tensor.data_ptr() == dense.data_ptr()
    for invalid in (packed[0], packed[1::2].float(), target):
        with pytest.raises(ValueError, match="up"):
            index.load({"up": invalid})
