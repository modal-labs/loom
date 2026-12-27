import pytest
import torch

from .bf16_grad import accumulate_bf16, pack_bf16, reduce_bf16
from .rounding import RoundingKey, RoundingStream


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_strided_bf16_accumulation(device: str, dtype: torch.dtype) -> None:
    # At ±1 a 1/512 increment is a quarter of a BF16 spacing.
    signs = torch.tensor([1, -1], dtype=dtype, device=device)
    grad = (signs / 512).expand(1027, 2).T
    storage = torch.ones(2, 2054, dtype=torch.bfloat16, device=device)
    previous = storage[:, ::2]
    previous[1].neg_()
    stream = RoundingStream.GRAD_ACCUMULATION
    draws = RoundingKey(17).draws(stream).uniform(grad.shape)
    expected = signs.cpu()[:, None] * (1 + (draws < 0.25) / 128)
    result = accumulate_bf16(grad, previous, RoundingKey(17, device).draws(stream))
    assert result is previous
    assert torch.equal(result.cpu(), expected)
    assert (storage[:, 1::2] == 1).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_first_gradient(device: str) -> None:
    # Include a NaN with all payload bits in the discarded half.
    bits = torch.tensor([0, -2147483648, 0x7F800000, 0x7F800001], dtype=torch.int32)
    grad = bits.view(torch.float32).to(device)
    key = RoundingKey(7, device)
    draws = key.draws(RoundingStream.GRAD_ACCUMULATION)
    out = accumulate_bf16(grad, None, draws)
    assert torch.equal(out[:3].view(torch.int16), grad[:3].bfloat16().view(torch.int16))
    assert out[3].isnan()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_wire_stochastic_rounding(device: str) -> None:
    # At ±1 a 1/512 increment is a quarter of a BF16 spacing.
    signs = torch.tensor([1.0, -1.0], device=device)[:, None]
    grad = (signs * (1 + 1 / 512)).expand(2, 1031).contiguous()[:, :1027]
    stream = RoundingStream.GRAD_REDUCE_SCATTER
    draws = RoundingKey(17).draws(stream).uniform(grad.shape)
    expected = signs.cpu() * (1 + (draws < 0.25) / 128)
    # Simulate adjacent spans in the send buffer, with odd logical row starts.
    send = torch.full((2, 1033), 42, device=device, dtype=torch.bfloat16)
    result = send[:, 3:-3]
    pack_bf16(grad, RoundingKey(17, device).draws(stream), out=result)
    assert torch.equal(result.cpu(), expected)
    assert (send[:, :3] == 42).all() and (send[:, -3:] == 42).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_wire_special_values(device: str) -> None:
    # Include a NaN with all payload bits in the discarded half.
    bits = torch.tensor([0, -2147483648, 0x7F800000, 0x7F800001], dtype=torch.int32)
    grad = bits.view(torch.float32).to(device)
    key = RoundingKey(7, device)
    draws = key.draws(RoundingStream.GRAD_REDUCE_SCATTER)
    out = pack_bf16(grad[None], draws)[0]
    assert torch.equal(out[:3].view(torch.int16), grad[:3].bfloat16().view(torch.int16))
    assert out[3].isnan()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_wire_accumulates_in_rank_order(device: str) -> None:
    # Column 0 distinguishes FP32 from BF16 accumulation, column 1 detects
    # reassociation. Include a gap between sources and a short final tile.
    rows = torch.tensor(
        [[1, 2**24], [1 / 512, 1], [-1, -(2**24)], [0, 3]],
        dtype=torch.bfloat16,
        device=device,
    ).repeat(1, 515)[:, :1027]
    out = torch.empty(1027, device=device)
    reduce_bf16(rows, out)
    assert torch.all(out[::2] == 1 / 512)
    assert torch.all(out[1::2] == 3)
