from __future__ import annotations

import pytest
import torch

from .mxfp8_wire import pack_mxfp8, reduce_mxfp8, wire_bytes
from .rounding import RoundingKey, RoundingStream

_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", _DEVICES)
def test_tail_and_strided_collective_rows(device: str) -> None:
    # A full block followed by one value, with a different scale for each.
    x = torch.zeros(2, 36, device=device)[:, 1:34]
    x[:, 0] = torch.tensor([448.0, 480.0], device=device)
    x[:, 32] = -1
    wire = pack_mxfp8(x, key=RoundingKey(7, device))
    assert wire.shape == (2, wire_bytes(33)) == (2, 35)
    assert wire[:, 33:].tolist() == [[127, 119], [128, 119]]
    assert wire[:, 32].tolist() == [0xF8, 0xF8]
    assert torch.equal(wire, pack_mxfp8(x.cpu(), key=RoundingKey(7)).to(device))
    joined = torch.zeros(2, 39, dtype=torch.uint8, device=device)
    joined[:, 1:36] = wire
    out = torch.empty(35, device=device)[1:34]
    reduce_mxfp8(joined[:, 1:36], out)
    assert torch.equal(out, x.sum(0))
    x.zero_()
    x[0, 32] = 2.0**-120
    wire = pack_mxfp8(x, key=RoundingKey(7, device))
    assert wire[:, 33:].tolist() == [[0, 1], [0, 0]]


@pytest.mark.parametrize("width", [32, 33])
def test_cpu_wire_philox_row_stride(width: int) -> None:
    key = RoundingKey(123)
    x = torch.full((5, width), 456.0)
    x[:, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    packed = pack_mxfp8(x, key=key)
    # 456 has scale two and rounds to 480 with probability 1/4. A short
    # final block consumes only the Philox words needed by its live values.
    draws = key.draws(RoundingStream.GRAD_REDUCE_SCATTER)
    u = draws.uniform((len(x), width + (-width % 4)))[:, :width]
    assert (packed[:, :3] == 127).all()
    assert torch.equal(packed[:, 3:width], 0x76 + (u[:, 3:] < 0.25).byte())
    assert (packed[:, width:] == 128).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_stochastic_wire_replay_and_upper_neighbor(device: str) -> None:
    key = RoundingKey(8195, device)
    x = torch.full((32771,), 456.0, device=device)
    x[1::2].neg_()
    q = pack_mxfp8(x[None], key=key)
    assert not torch.equal(q, pack_mxfp8(x[None], key=key.site("other")))
    assert torch.equal(q, pack_mxfp8(x[None], key=key))
    # 456 needs the next scale to represent its upper neighbor, 480.
    y = torch.empty_like(x)
    reduce_mxfp8(q, y)
    y *= x.sign()
    assert ((y == 448) | (y == 480)).all()
    assert (y == 480).float().mean().item() == pytest.approx(0.25, abs=0.015)


@pytest.mark.parametrize("device", _DEVICES)
def test_sum_sources_in_rank_order_in_fp32(device: str) -> None:
    x = torch.tensor([2.0**23, 0.5, -(2.0**23), 256, 1, -256], device=device)
    x = x[:, None].repeat(1, 1031)
    q = pack_mxfp8(x, key=RoundingKey(23, device))
    y = torch.empty(x.size(1), device=device)
    reduce_mxfp8(q, y)
    # 2**23 + 0.5 loses the half in FP32. 256 + 1 keeps the one in FP32.
    assert (y == 1).all()
