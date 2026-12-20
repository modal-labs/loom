import pytest
import torch

from .bf16_grad import accumulate_bf16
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
    draws = RoundingKey(17).draws(grad.numel(), stream).uniform(grad.shape)
    expected = signs.cpu()[:, None] * (1 + (draws < 0.25) / 128)
    result = accumulate_bf16(
        grad, previous, RoundingKey(17, device).draws(grad.numel(), stream)
    )
    assert result is previous
    assert torch.equal(result.cpu(), expected)
    assert (storage[:, 1::2] == 1).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bf16_first_gradient(device: str) -> None:
    # Include a NaN with all payload bits in the discarded half.
    bits = torch.tensor([0, -2147483648, 0x7F800000, 0x7F800001], dtype=torch.int32)
    grad = bits.view(torch.float32).to(device)
    key = RoundingKey(7, device)
    draws = key.draws(grad.numel(), RoundingStream.GRAD_ACCUMULATION)
    out = accumulate_bf16(grad, None, draws)
    assert torch.equal(out[:3].view(torch.int16), grad[:3].bfloat16().view(torch.int16))
    assert out[3].isnan()
