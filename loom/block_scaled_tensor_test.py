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
from loom.block_scaled_tensor import (
    BlockScaledModule,
    prepare_block_scaled_fsdp,
    resolve_block_shape,
)
from loom.train import training_optimizer

_FORMATS = (DType.MXFP4, DType.MXFP8, DType.NVFP4)


def _weight(fmt: DType) -> BlockScaledTensor:
    shape = (256, 128) if fmt == DType.FP8_BLOCK else (4, 8, 64)
    return BlockScaledTensor.quantize(torch.randn(shape), fmt)


def _check(actual: Tensor, expected: Tensor) -> None:
    assert isinstance(actual, BlockScaledTensor)
    assert isinstance(expected, BlockScaledTensor)
    assert actual.shape == expected.shape and actual.format == expected.format
    assert actual.block_shape == expected.block_shape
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
    with pytest.raises(ValueError, match="only 32×32"):
        weight.requires_grad_()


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


def _mxfp8_bank(block_shape: tuple[int, int]) -> BlockScaledTensor:
    return BlockScaledTensor.quantize(
        torch.randn(4, 64, 64), DType.MXFP8, block_shape=block_shape
    )


@pytest.mark.parametrize("block_shape", [(1, 32), (32, 32), (32, 1)])
def test_mxfp8_views_and_shards(block_shape: tuple[int, int]) -> None:
    bank = _mxfp8_bank(block_shape)
    h, w = block_shape
    for x in (bank, bank[0]):
        assert isinstance(x, BlockScaledTensor)
        assert x.block_shape == block_shape
        assert x.stride() == x.blocks.stride()
        first, last = x.split([32, 32], dim=-2)
        _check(last, x.narrow(-2, 32, 32))
        _check(torch.cat((first, last), dim=-2), x)
        assert isinstance(last, BlockScaledTensor)
        assert (
            last.scales.data_ptr() == x.scales.narrow(-2, 32 // h, 32 // h).data_ptr()
        )
        zeros = x.new_zeros((*x.shape[:-2], 32, 64))
        assert isinstance(zeros, BlockScaledTensor)
        assert zeros.scales.shape == (*x.shape[:-2], 32 // h, 64 // w)
        flat = x.view(-1)
        assert isinstance(flat, BlockScaledTensor) and flat.block_shape == block_shape
        for restored in (flat.view(x.shape), flat.as_strided(x.shape, x.stride())):
            _check(restored, x)
            assert isinstance(restored, BlockScaledTensor)
            assert all(
                a.data_ptr() == b.data_ptr()
                for a, b in zip(restored.parts, x.parts, strict=True)
            )
        if h > 1:
            with pytest.raises(ValueError, match="32 rows"):
                x.split(16, dim=-2)
            with pytest.raises(ValueError, match="32 rows"):
                x.narrow(-2, 1, 32)


def test_mxfp8_trainable_shard() -> None:
    master = torch.randn(64, 96)
    layer = _Bank(BlockScaledTensor.quantize(master, DType.MXFP8, block_shape=(32, 32)))
    assert layer.state_dict().keys() == {"proj_blocks", "proj_scales"}
    weight = layer.proj.requires_grad_()
    assert layer.state_dict().keys() == {"proj"}
    master[:, 32:].neg_()
    weight.detach().narrow(1, 32, 64).copy_(master[:, 32:])
    _check(
        weight, BlockScaledTensor.quantize(master, DType.MXFP8, block_shape=(32, 32))
    )
    with pytest.raises(ValueError, match="align"):
        weight.narrow(1, 16, 64)


def test_idle_expert_has_dense_zero_gradient() -> None:
    from loom.kernels.moe.torch_mlp import empty_expert_output

    weight = _mxfp8_bank((32, 32)).requires_grad_()
    x = torch.empty(0, 64, dtype=torch.bfloat16, requires_grad=True)
    dx, dw = torch.autograd.grad(empty_expert_output(x, weight).sum(), (x, weight))
    assert dx.shape == x.shape
    torch.testing.assert_close(dw, torch.zeros(weight.shape, dtype=torch.float32))


def test_mxfp8_rejects_mismatched_layouts() -> None:
    tiled, rows = _mxfp8_bank((32, 32)), _mxfp8_bank((1, 32))
    with pytest.raises(TypeError, match="packed_cast"):
        BlockScaledTensor.quantize(tiled, "mxfp8")
    with pytest.raises(ValueError, match="block shape"):
        resolve_block_shape(DType.MXFP8, (16, 16))
    with pytest.raises(ValueError, match="block shape"):
        BlockScaledTensor(rows.blocks, rows.scales[:, ::2], format=DType.MXFP8)
    with pytest.raises(ValueError):
        rows.copy_(tiled)
    with pytest.raises(ValueError):
        torch.cat((tiled, rows), dim=1)
    with pytest.raises(ValueError, match="block shape"):
        _Bank(rows).load_state_dict(_Bank(tiled).state_dict(), assign=True)


def test_empty_mxfp8_layout_inference() -> None:
    empty = torch.empty(0, 64)
    tiled = BlockScaledTensor.quantize(empty, "mxfp8", block_shape=(32, 32))
    # A zero row count cannot distinguish 1x32 from 32x32.
    assert tiled.block_shape == (1, 32)
    vertical = tiled.packed_cast("mxfp8", block_shape=(32, 1))
    assert vertical.block_shape == (32, 1)
    assert vertical.scales.shape == (0, 64)
    transposed = vertical.packed_cast_adjoint("mxfp4")
    assert transposed.blocks.shape == (64, 0, 16)
    assert transposed.dequantize(dtype=torch.float32).shape == (64, 0)


@pytest.mark.parametrize("fmt", (*_FORMATS, DType.FP8_BLOCK))
@pytest.mark.parametrize("shape", [(0, 128, 128), (2, 0, 128), (2, 128, 0)])
def test_empty_projection(fmt: DType, shape: tuple[int, int, int]) -> None:
    weight = BlockScaledTensor.expert_weight(fmt, *shape)
    assert isinstance(weight, BlockScaledTensor)
    assert weight.shape == shape
    assert weight.block_shape == resolve_block_shape(fmt, None)
    out = weight.dequantize()
    assert out.shape == shape and out.dtype == torch.bfloat16
    _check(weight.view(-1).view(shape), weight)
    _check(weight.view(-1).as_strided(shape, out.stride()), weight)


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
        for bank in (
            *map(_weight, (*_FORMATS, DType.FP8_BLOCK)),
            _mxfp8_bank((32, 32)),
            _mxfp8_bank((32, 1)),
        ):
            fmt = bank.format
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
                if bank.is_mxfp8_2d:
                    cases.extend([(2, bank), (0, bank[0]), (1, bank[0])])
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
                path = root / f"{fmt}-{bank.block_shape}-{weight.size(0)}"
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
