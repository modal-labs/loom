from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.rounding import RoundingDraws, RoundingKey, RoundingStream
from loom.numerics import DType

if TYPE_CHECKING:
    from quack.blockscaled.operand import BlockScaledOperand

pytestmark = pytest.mark.gpu(sm=(100, 103))


def _adjoint(
    weight: BlockScaledOperand,
    outer: torch.Tensor | None,
    *,
    rounding: RoundingDraws | None = None,
    replica_rounding: torch.Tensor | None = None,
) -> BlockScaledOperand:
    from loom.kernels.blockscaled import MXFP8Buffers, convert
    from loom.kernels.moe.weights.blockscaled import NativePeerWeight

    bank = NativePeerWeight(
        weight,
        DType.NVFP4,
        DType.NVFP4,
        expert_scales=outer,
        _replica_rounding=replica_rounding,
    )
    dst = MXFP8Buffers.empty(weight.shape, bank.device)
    return convert(bank, dst, transpose=True, rounding=rounding).operand()


@pytest.mark.parametrize("n,k", [(32, 32), (160, 224), (256, 384)])
def test_requantized_nvfp4_adjoint_matches_reference_bytes(n: int, k: int) -> None:
    from loom.kernels.moe.weights.blockscaled import _weight_operand

    gen = torch.Generator(device="cuda").manual_seed(6583)
    values = torch.randint(
        256, (3, n, k // 2), generator=gen, device="cuda", dtype=torch.uint8
    )
    # Include zero scale groups, both signed zeros and very different expert scales.
    scales = torch.randint(
        127, (3, n, k // 16), generator=gen, device="cuda", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    # Exercise both halves of a packed BF16 multiplier, including negative zero.
    values[:, :2, :8] = 0x22
    scales.view(torch.uint8)[:, 0, 0] = 0xB8  # -1
    scales.view(torch.uint8)[:, 1, 0] = 0x80  # -0
    outer = torch.tensor([0.0, 0.000341, 2.75], device="cuda")
    bank = BlockScaledTensor(values, scales, outer, format=DType.NVFP4)
    ref = _weight_operand(BlockScaledTensor.quantize(bank.dequantize().mT, DType.MXFP8))
    actual = _adjoint(_weight_operand(bank), outer)
    assert actual.shape == ref.shape
    assert actual.qdata.stride() == ref.qdata.stride()
    assert torch.equal(actual.qdata.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(actual.scale.view(torch.uint8), ref.scale.view(torch.uint8))
    # Both nibbles must preserve E2M1 negative zero through the E4M3 conversion.
    codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
    assert (actual.qdata.view(torch.uint8)[codes == 8] == 0x80).all()


def test_weight_stochastic_rounding_replay_and_probability() -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.moe.weights.blockscaled import _weight_operand

    n, k = 64, 4096
    values = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    values[:, 1::2] = 0xAA
    scales = torch.ones((1, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    # This value is off the BF16 grid: using BF16 decoded weights before SR
    # would give the wrong upper-neighbor frequency (0.5625 instead of 0.536).
    outer = torch.tensor([1.067], device="cuda")
    bank = _weight_operand(BlockScaledTensor(values, scales, outer, format=DType.NVFP4))
    key = RoundingKey(0xA987654398765432, "cuda", rank=13)
    stream = RoundingStream.ADJOINT_WEIGHT
    first = _adjoint(bank, outer, rounding=key.draws(stream))
    second = _adjoint(bank, outer, rounding=key.site("other").draws(stream))
    assert not torch.equal(
        first.qdata.view(torch.uint8), second.qdata.view(torch.uint8)
    )
    replay = _adjoint(bank, outer, rounding=key.draws(stream))
    assert torch.equal(first.qdata.view(torch.uint8), replay.qdata.view(torch.uint8))
    assert torch.equal(first.scale.view(torch.uint8), replay.scale.view(torch.uint8))
    exp = unpack_scale_blocked_to_2d(first.scale.view(torch.uint8), k, n // 32)
    assert (exp == 119).all()
    z = first.qdata.mT.float() / 256
    assert (z[:, :, ::2] > 0).all() and (z[:, :, 1::2] < 0).all()
    for magnitudes in (z[:, :, ::2], z[:, :, 1::2].abs()):
        assert ((magnitudes == 1.0) | (magnitudes == 1.125)).all()
        assert (magnitudes == 1.125).float().mean().item() == pytest.approx(
            0.536, abs=0.007
        )


def test_stochastic_adjoint_uses_covering_scale_and_replays_in_cuda_graph() -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.moe.weights.blockscaled import _weight_operand

    n, k = 64, 128
    values = torch.full((1, n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    scales = torch.ones((1, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    outer = torch.tensor([456.0], device="cuda")
    bank = _weight_operand(BlockScaledTensor(values, scales, outer, format=DType.NVFP4))
    rounding = RoundingKey(47321, "cuda").draws(RoundingStream.ADJOINT_WEIGHT)
    nearest = _adjoint(bank, outer)
    assert (nearest.qdata.float() == 448).all()
    assert (
        unpack_scale_blocked_to_2d(nearest.scale.view(torch.uint8), k, n // 32) == 127
    ).all()
    reference = _adjoint(bank, outer, rounding=rounding)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = _adjoint(bank, outer, rounding=rounding)
    graph.replay()
    assert torch.equal(
        replay.qdata.view(torch.uint8), reference.qdata.view(torch.uint8)
    )
    assert (
        unpack_scale_blocked_to_2d(replay.scale.view(torch.uint8), k, n // 32) == 128
    ).all()
    first = replay.qdata.float() * 2
    assert ((first == 448) | (first == 480)).all()
    assert (first == 480).float().mean().item() == pytest.approx(0.25, abs=0.025)


@pytest.mark.parametrize("n,k", [(96, 160), (128, 256)])
def test_adjoint_packed_philox_words_match_cute_cast(n: int, k: int) -> None:
    from loom.kernels.blockscaled.rows import cast_mxfp8_rows
    from loom.kernels.moe.weights.blockscaled import _weight_operand

    e = 3
    g = torch.Generator(device="cuda").manual_seed(8991)
    codes = torch.randint(16, (e, n, k), device="cuda", dtype=torch.uint8, generator=g)
    # Every quartet contains a 6, so reordering quartets preserves each MX scale.
    codes[:, ::4] = 7
    values = codes[..., ::2] | (codes[..., 1::2] << 4)
    scales = torch.ones((e, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    outer = torch.tensor([1.0625, 1.03125, 2.125], device="cuda")
    bank = BlockScaledTensor(values, scales, outer, format=DType.NVFP4)
    rounding = RoundingKey(0xFEDCBA9876543210, "cuda", rank=3).draws(
        RoundingStream.ADJOINT_WEIGHT
    )
    actual = _adjoint(_weight_operand(bank), outer, rounding=rounding)

    # CuTe consumes four words across consecutive quartets. The weight cast
    # consumes the same four words across alternating rows of each eight-row group.
    def in_counter_order(matrix: torch.Tensor) -> torch.Tensor:
        return (
            matrix.reshape(e, k // 8, 4, 2, n // 4, 4)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(e * k, n)
            .contiguous()
        )

    rows = in_counter_order(bank.dequantize().mT)
    ends = torch.arange(0, (e + 1) * k, k, device="cuda", dtype=torch.int32)
    expected, _ = cast_mxfp8_rows(rows, ends, rounding=rounding)
    assert torch.equal(
        in_counter_order(actual.qdata.mT.view(torch.uint8)),
        expected.view(torch.uint8),
    )


def test_replica_rounding_uses_both_halves_of_the_owner_key() -> None:
    from loom.kernels.moe.weights.blockscaled import _weight_operand

    # Home and guest have identical low words. The high word must still change
    # the result, and the guest must replay its owner's counter at local index 0.
    w = torch.randn(
        1,
        128,
        128,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(17),
    )
    packed = BlockScaledTensor.quantize(w.expand(2, -1, -1), DType.NVFP4)
    operand = _weight_operand(packed)
    keys = torch.tensor([73, (1 << 63) + 73], device="cuda", dtype=torch.uint64)
    result = _adjoint(operand, packed.expert_scales, replica_rounding=keys)
    home, guest = result.qdata.view(torch.uint8)
    assert not torch.equal(home, guest)
    single = BlockScaledTensor.quantize(w, DType.NVFP4)
    expected = _adjoint(
        _weight_operand(single),
        single.expert_scales,
        rounding=RoundingDraws(keys[1:], 0),
    )
    assert torch.equal(guest, expected.qdata[0].view(torch.uint8))


@pytest.mark.parametrize("block", [(32, 32), (32, 1)])
def test_prepare_reblocks_mxfp8(block: tuple[int, int]) -> None:
    from loom.kernels.moe.weights.blockscaled import prepare_weight

    x = torch.randn(2, 96, 160, device="cuda")
    source = BlockScaledTensor.quantize(x, DType.MXFP8, block_shape=block)
    rowwise = BlockScaledTensor.quantize(
        source.dequantize(dtype=torch.float32), DType.MXFP8
    )
    actual = prepare_weight(source).forward_operand
    ref = prepare_weight(rowwise).forward_operand
    assert torch.equal(actual.qdata.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(actual.scale.view(torch.uint8), ref.scale.view(torch.uint8))
