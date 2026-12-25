from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.rounding import RoundingKey, RoundingStream
from loom.numerics import DType

_LAYOUTS = (
    (DType.MXFP8, (1, 32)),
    (DType.MXFP4, (1, 32)),
    (DType.NVFP4, (1, 16)),
    (DType.MXFP8, (32, 32)),
    (DType.MXFP8, (32, 1)),
    (DType.FP8_BLOCK, (128, 128)),
)


def _equal(x: Tensor, y: Tensor) -> None:
    assert x.shape == y.shape and x.dtype == y.dtype
    a = x.cpu().contiguous().reshape(-1).view(torch.uint8)
    b = y.cpu().contiguous().reshape(-1).view(torch.uint8)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def _same_storage(x: BlockScaledTensor, y: BlockScaledTensor) -> None:
    assert isinstance(x, BlockScaledTensor)
    assert (
        x.shape == y.shape and x.format == y.format and x.block_shape == y.block_shape
    )
    for a, b in zip(x.parts, y.parts, strict=True):
        _equal(a, b)


@pytest.mark.parametrize("format,block", _LAYOUTS)
@pytest.mark.parametrize("sr", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_compact_round_trip(
    format: DType, block: tuple[int, int], sr: bool, device: str
) -> None:
    gen = torch.Generator().manual_seed(155)
    x = torch.randn(2, 256, 128, generator=gen).mT
    x[0].zero_()
    x[1, :32] *= 4096.0
    x[:, ::2, ::2].neg_()
    seed, stream = 0x82345678AACCEEFF, RoundingStream.ADJOINT_WEIGHT
    draws = RoundingKey(seed, device).draws(stream) if sr else None
    cpu = RoundingKey(seed).draws(stream) if sr else None
    w = BlockScaledTensor.quantize(
        x.to(device), format, block_shape=block, rounding=draws
    )
    ref = BlockScaledTensor.quantize(x, format, block_shape=block, rounding=cpu)
    _same_storage(w, ref)
    result = w.dequantize()
    assert type(result) is Tensor and result.dtype == torch.bfloat16
    assert result.is_contiguous() and w.storage_bytes < result.nbytes
    _equal(result, ref.dequantize())
    assert not result[0].any()
    tolerance = {DType.MXFP8: 0.04, DType.NVFP4: 0.13}
    limit = 0.2 if sr else tolerance.get(format, 0.2)
    assert (result[1].cpu().float() - x[1]).norm() / x[1].norm() < limit
    expected = ref.dequantize(dtype=torch.float32)
    _equal(w.dequantize(dtype=torch.float32), expected)
    # The packed path must round once from decoded FP32 even for NVFP4 outer scales.
    adjoint = w.packed_cast_adjoint(DType.MXFP8, rounding=draws)
    _same_storage(
        adjoint, BlockScaledTensor.quantize(expected.mT, DType.MXFP8, rounding=cpu)
    )


@pytest.mark.parametrize("format,block", _LAYOUTS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_reblock_and_transpose(
    format: DType, block: tuple[int, int], device: str
) -> None:
    x = torch.randn(128, 256, generator=torch.Generator().manual_seed(17)).bfloat16()
    source = BlockScaledTensor.quantize(x.to(device), DType.MXFP8, block_shape=(32, 32))
    reference = BlockScaledTensor.quantize(
        x, DType.MXFP8, block_shape=(32, 32)
    ).dequantize(dtype=torch.float32)
    _same_storage(
        source.packed_cast(format, block_shape=block),
        BlockScaledTensor.quantize(reference, format, block_shape=block),
    )
    _same_storage(
        source.packed_cast_adjoint(format, block_shape=block),
        BlockScaledTensor.quantize(reference.mT, format, block_shape=block),
    )


@pytest.mark.gpu
def test_nvfp4_outer_rounding() -> None:
    # Dividing each expert peak by 2688 via a rounded reciprocal loses an ULP.
    x = torch.randn(47, 5, 48, generator=torch.Generator().manual_seed(785))
    _same_storage(
        BlockScaledTensor.quantize(x.cuda(), "nvfp4"),
        BlockScaledTensor.quantize(x, "nvfp4"),
    )


def test_empty_and_invalid_inputs() -> None:
    shard = BlockScaledTensor.quantize(
        torch.empty(0, 32, 64), DType.MXFP8, block_shape=(32, 32)
    )
    assert shard.packed_cast_adjoint(DType.MXFP4).dequantize().shape == (0, 64, 32)
    for fmt in (DType.MXFP4, DType.NVFP4):
        with pytest.raises(ValueError):
            BlockScaledTensor.quantize(torch.empty(16, 30), fmt)
    with pytest.raises(ValueError):
        BlockScaledTensor.quantize(torch.ones(16, 32), DType.MXFP4).packed_cast_adjoint(
            DType.MXFP8
        )
    with pytest.raises(ValueError):
        shard.dequantize(dtype=torch.uint8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_stochastic_rounding_neighbors_and_replay(device: str) -> None:
    x = torch.full(
        (128, 256), 456.0, device=device, dtype=torch.float16, requires_grad=True
    )
    ref = BlockScaledTensor.quantize(x, DType.MXFP8)
    assert not ref.requires_grad
    assert (ref.scales == 128).all() and (ref.dequantize() == 448).all()
    draws = RoundingKey(91, device).draws(RoundingStream.ADJOINT_WEIGHT)
    stoch = BlockScaledTensor.quantize(x, DType.MXFP8, rounding=draws)
    _same_storage(stoch, BlockScaledTensor.quantize(x, DType.MXFP8, rounding=draws))
    assert torch.equal(stoch.scales, ref.scales)
    y = stoch.dequantize(dtype=torch.float16)
    assert ((y == 448) | (y == 480)).all()
    assert (y == 480).float().mean().item() == pytest.approx(0.25, abs=0.01)


@pytest.mark.gpu
def test_packed_adjoint_replays_with_updated_seed() -> None:
    x = torch.randn(2, 96, 160, device="cuda", dtype=torch.bfloat16)
    w = BlockScaledTensor.quantize(x, DType.NVFP4)
    draws = RoundingKey(29, "cuda").draws(RoundingStream.ADJOINT_WEIGHT)
    first = w.packed_cast_adjoint(DType.MXFP8, rounding=draws)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = w.packed_cast_adjoint(DType.MXFP8, rounding=draws)
    graph.replay()
    _same_storage(y, first)
    draws.seed.fill_(2**63 + 11)
    graph.replay()
    assert not torch.equal(y.blocks.view(torch.uint8), first.blocks.view(torch.uint8))
    _same_storage(y, w.packed_cast_adjoint(DType.MXFP8, rounding=draws))
