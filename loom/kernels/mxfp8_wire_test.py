from __future__ import annotations

import pytest
import torch

from .mxfp8_wire import pack_mxfp8, unpack_mxfp8, wire_bytes
from .rounding_rng import SeedGenerator

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_tail_and_strided_collective_rows(device: str) -> None:
    # A full block followed by one value, with a different scale for each.
    x = torch.zeros(2, 36, device=device)[:, 1:34]
    x[:, 0] = torch.tensor([464.0, 465.0], device=device)
    x[:, 32] = -1
    wire = pack_mxfp8(x)
    assert wire.shape == (2, wire_bytes(33)) == (2, 35)
    assert wire[:, 33:].tolist() == [[127, 119], [128, 119]]
    assert wire[:, 32].tolist() == [0xF8, 0xF8]
    assert torch.equal(wire, pack_mxfp8(x.cpu()).to(device))
    joined = torch.zeros(2, 39, dtype=torch.uint8, device=device)
    joined[:, 1:36] = wire
    restored = unpack_mxfp8(joined[:, 1:36], 33)
    x[:, 0] = torch.tensor([448.0, 480.0], device=device)
    assert torch.equal(restored, x)


@pytest.mark.parametrize("device", _DEVICES)
def test_stochastic_wire_replay_and_upper_neighbor(device: str) -> None:
    gen = SeedGenerator(8195, device)
    x = torch.full((8, 4099), 456.0, device=device, dtype=torch.bfloat16)
    x[:, 1::2].neg_()
    saved = gen.state_dict()
    q = pack_mxfp8(x, rng=gen)
    assert not torch.equal(q, pack_mxfp8(x, rng=gen))
    gen.load_state_dict(saved)
    assert torch.equal(q, pack_mxfp8(x, rng=gen))
    # 456 rounds to 448 with RNE. SR needs the next scale to represent 480.
    assert torch.equal(unpack_mxfp8(pack_mxfp8(x), x.size(1)), x.sign() * 448)
    y = unpack_mxfp8(q, x.size(1)) * x.sign()
    assert ((y == 448) | (y == 480)).all()
    assert (y == 480).float().mean().item() == pytest.approx(0.25, abs=0.015)


@pytest.mark.parametrize("device", _DEVICES)
def test_sum_sources_in_rank_order_before_bf16_cast(device: str) -> None:
    x = torch.tensor([2.0**23, 0.5, -(2.0**23), 256, 1, -256], device=device)
    x = x[:, None].repeat(1, 1031)
    q = pack_mxfp8(x)
    y = unpack_mxfp8(q, x.size(1), dtype=torch.bfloat16, reduce=True)
    # 2**23 + 0.5 loses the half in FP32. 256 + 1 keeps the one in FP32.
    assert y.dtype == torch.bfloat16
    assert y.shape == (1031,)
    assert (y == 1).all()
