import pytest
import torch

from loom.kernels.rounding import (
    RoundingKey,
    RoundingStream,
    bind_rounding_seed,
    model_rounding_key,
)


def test_philox4x32_10_zero_vector() -> None:
    words = (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    expected = torch.tensor([(w >> 8) * 2**-24 for w in words])
    assert torch.equal(RoundingKey(0).draws(4).uniform(), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_microbatch_rounding_is_stateless(device: str) -> None:
    model = torch.nn.Linear(1, 1, device=device)
    key = model_rounding_key(model)
    layer = key.site("layer.1")
    seed = 2**64 - 1
    bind_rounding_seed(model, seed, 1)
    offsets = {layer.draws(127, op).block_offset.item() for op in RoundingStream}
    assert len(offsets) == len(RoundingStream)
    expected = layer.draws(127).uniform()
    assert not torch.equal(expected, key.site("layer.2").draws(127).uniform())
    assert torch.equal(expected, layer.draws(127).uniform())
    bind_rounding_seed(model, None, 1)
    first = layer.draws(127).uniform()
    bind_rounding_seed(model, None, 1)
    assert not torch.equal(first, layer.draws(127).uniform())
    bind_rounding_seed(model, seed, 1)
    assert torch.equal(expected, layer.draws(127).uniform())
    assert set(model.state_dict()) == {"weight", "bias"}
