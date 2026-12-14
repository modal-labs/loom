from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load, save
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard

from loom import BlockScaledTensor, DType
from loom._testing import run_cpu_workers
from loom.block_scaled_tensor import BlockScaledModule, prepare_block_scaled_fsdp
from loom.train import training_optimizer

_FORMATS = (DType.MXFP4, DType.MXFP8, DType.NVFP4)


def _weight(fmt: DType) -> BlockScaledTensor:
    def data(*shape: int) -> Tensor:
        return torch.randint(256, shape, dtype=torch.uint8)

    if fmt == DType.FP8_BLOCK:
        return BlockScaledTensor(
            data(256, 128).view(torch.float8_e4m3fn), torch.rand(2, 1), format=fmt
        )
    if fmt == DType.MXFP4:
        return BlockScaledTensor(data(4, 8, 2, 16), data(4, 8, 2), format=fmt)
    if fmt == DType.MXFP8:
        return BlockScaledTensor(
            data(4, 8, 64).view(torch.float8_e4m3fn), data(4, 8, 2), format=fmt
        )
    return BlockScaledTensor(
        data(4, 8, 32),
        data(4, 8, 4).view(torch.float8_e4m3fn),
        torch.arange(4, dtype=torch.float32),
        format=fmt,
    )


def _check(actual: Tensor, expected: Tensor) -> None:
    assert isinstance(actual, BlockScaledTensor)
    assert isinstance(expected, BlockScaledTensor)
    assert actual.shape == expected.shape and actual.format == expected.format
    for a, b in zip(actual.parts, expected.parts, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


class _Bank(BlockScaledModule):
    def __init__(self, weight: Tensor) -> None:
        assert isinstance(weight, BlockScaledTensor)
        super().__init__()
        self.proj = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        assert isinstance(self.proj, BlockScaledTensor)
        _check(self.proj, self.expected)
        # Save the packed tensors for backward across FSDP's reshard.
        return (self.proj.blocks.view(torch.uint8) * x).sum()


@pytest.mark.parametrize("fmt", _FORMATS)
def test_checkpoint_and_meta_load(fmt: DType) -> None:
    weight = _weight(fmt)
    assert weight.shape == (4, 8, 64) and weight.dtype == torch.bfloat16
    layer = _Bank(weight.clone())
    model = nn.Sequential(layer)
    assert list(dict(model.named_parameters())) == ["0.proj"]
    state = get_model_state_dict(model)
    expected = {"0.proj_blocks", "0.proj_scales"}
    if fmt == DType.NVFP4:
        expected.add("0.proj_expert_scales")
    assert state.keys() == expected
    assert all(type(t) is Tensor for t in state.values())
    state = cast(dict[str, Tensor], state)
    assert weight.storage_bytes == sum(t.nbytes for t in state.values())
    model.to("meta")
    model.load_state_dict(load(save(state)), assign=True)
    _check(layer.proj, weight)
    with pytest.raises(ValueError):
        model.load_state_dict({"0.proj_blocks": weight.blocks}, strict=False)
    with pytest.raises(ValueError):
        weight.chunk(2, -1)


def test_per_token_nvfp4_without_outer_scale() -> None:
    weight = _weight(DType.NVFP4)[0]
    assert isinstance(weight, BlockScaledTensor)
    tokens = BlockScaledTensor(weight.blocks, weight.scales, format=DType.NVFP4)
    assert tokens.shape == (8, 64)
    model = _Bank(tokens)
    state = model.state_dict()
    assert state.keys() == {"proj_blocks", "proj_scales"}
    model.load_state_dict(load(save(state)))
    _check(model.proj, tokens)


def test_fp8_native_checkpoint_and_row_alignment() -> None:
    weight = _weight(DType.FP8_BLOCK)
    assert weight.shape == (256, 128)
    assert weight.storage_bytes == weight.numel() + 2 * 4
    layer = BlockScaledModule()
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    state = layer.state_dict()
    assert state.keys() == {"weight", "weight_scale_inv"}
    assert state["weight"].dtype == torch.float8_e4m3fn
    torch.testing.assert_close(layer.weight_scale_inv, weight.scales)
    layer.to("meta")
    layer.load_state_dict(load(save(state)), assign=True)
    _check(layer.weight, weight)
    with pytest.raises(ValueError, match="weight_scale_inv"):
        layer.load_state_dict({"weight": weight.blocks}, strict=False)

    _check(weight[-128:], weight.chunk(2)[1])
    _check(torch.ops.aten.slice.Tensor(weight, 0, 128), weight.chunk(2)[1])
    _check(torch.cat(weight.split([128, 128])), weight)
    with pytest.raises(ValueError, match="128 rows"):
        weight.chunk(4)
    with pytest.raises(ValueError, match="128 rows"):
        weight[64:192]
    with pytest.raises(ValueError):
        BlockScaledTensor(weight.blocks, weight.scales.bfloat16(), format=weight.format)
    with pytest.raises(ValueError):
        BlockScaledTensor(weight.blocks[:, :-1], weight.scales, format=weight.format)


def _worker(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "init").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(4)
        for fmt in (*_FORMATS, DType.FP8_BLOCK):
            bank = _weight(fmt)
            layer = _Bank(bank.clone())
            replica = nn.Sequential(layer, nn.Linear(2, 2))
            assert isinstance(layer.proj, BlockScaledTensor)
            if rank:
                for part in layer.proj.parts:
                    part.zero_()
            training_optimizer(
                replica, torch.device("cpu"), 1e-3, broadcast_buffers=False
            )
            _check(layer.proj, bank)

            # Expert parallelism can leave a single local expert before FSDP.
            cases = [(0, bank)]
            if bank.ndim == 3:
                cases.extend([(1, bank), (1, bank[:1])])
            for dim, weight in cases:
                assert isinstance(weight, BlockScaledTensor)
                model = nn.Sequential(_Bank(weight.clone()))
                model[0].expected = weight
                fully_shard(
                    model,
                    mesh=mesh,
                    reshard_after_forward=True,
                    shard_placement_fn=lambda p: Shard(dim),
                )
                prepare_block_scaled_fsdp(model)
                p = model[0].proj
                assert isinstance(p, DTensor) and p.placements == (Shard(dim),)
                _check(p.to_local(), weight.chunk(2, dim)[rank])
                state = get_model_state_dict(model)
                assert all(isinstance(t, DTensor) for t in state.values())
                if fmt == DType.FP8_BLOCK:
                    assert state.keys() == {"0.proj", "0.proj_scale_inv"}
                    scales = state["0.proj_scale_inv"]
                    assert isinstance(scales, DTensor)
                    assert scales.placements == (Shard(0),)
                    torch.testing.assert_close(
                        scales.to_local(), weight.scales[rank : rank + 1]
                    )
                path = root / f"{fmt}-{weight.size(0)}"
                if dim == 0 or weight.size(0) == 1:
                    dcp.save(state, checkpoint_id=path)
                local = p.to_local()
                assert isinstance(local, BlockScaledTensor)
                for t in local.parts:
                    t.zero_()
                dcp.load(state, checkpoint_id=path)
                set_model_state_dict(model, state)
                _check(p.to_local(), weight.chunk(2, dim)[rank])
                _check(p.full_tensor(), weight)
                x = torch.ones(1, requires_grad=True)
                for _ in range(2):
                    model(x).backward()
                assert x.grad is not None
                assert x.grad.item() == 2 * weight.blocks.view(torch.uint8).sum().item()
    finally:
        dist.destroy_process_group()


def test_replica_sync_fsdp_gather_and_checkpoint_reshard(tmp_path: Path) -> None:
    run_cpu_workers(_worker, tmp_path)
