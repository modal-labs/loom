from __future__ import annotations

import pytest
import torch
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.linear import FP8BlockLinear, LoRALinear
from loom.numerics import DType

from .projections import configure_sampler_projections


def _base(k: int) -> FP8BlockLinear:
    values = torch.zeros(128, k)
    scales = torch.full((128, k // 32), 127, dtype=torch.uint8)
    if k >= 1024:
        values[0, :512:128] = torch.tensor([1, 1, -1, 3])
        scales[0, 0] = scales[0, 8] = 153
        values[1, 0] = values[2, 0] = 1
        values[1, 128] = -1
    return FP8BlockLinear(
        BlockScaledTensor(values.to(torch.float8_e4m3fn), scales, format=DType.MXFP8)
    )


def test_reject_partial_scale_tile() -> None:
    model = nn.Module()
    model.o_proj = _base(768)
    with pytest.raises(ValueError):
        configure_sampler_projections(model, 8)


def test_empty_shared_projection() -> None:
    model = nn.Module()
    model.shared_experts = nn.Module()
    down = _base(1024)
    model.set_submodule("shared_experts.down_proj", down)
    configure_sampler_projections(model, 8)
    x = torch.empty((0, 1024), dtype=torch.bfloat16)
    assert down(x).shape == (8, 0, 128)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    "path", ["o_proj", "down_proj", "shared_experts.down_proj", "q_b_proj"]
)
@pytest.mark.parametrize("rank", [17, 32, 256, 264])
def test_sampler_local_rounding_and_packed_updates(path: str, rank: int) -> None:
    layer = LoRALinear(_base(1024), rank, num_adapters=4)
    model = nn.Module()
    model.shared_experts = nn.Module()
    model.set_submodule(path, layer)
    configure_sampler_projections(model, 8)
    with torch.no_grad():
        for slot in range(4):
            factors = layer.adapter_for_slot(slot)
            a, b = factors.active_weights()
            a.zero_()
            a[:2, 0] = a[-1, 0] = 1
            b[1, 0] = 2**-9
            b[2, 1] = 2**-8
            b[2, -1] = 2**-16
            b[3, 0] = slot + 1
    model.cuda()
    x = torch.zeros(131, 1024, dtype=torch.bfloat16, device="cuda")
    x[:, ::128] = 1
    slots = torch.arange(4, device=x.device).repeat_interleave(
        torch.tensor([1, 63, 2, 65], device=x.device)
    )
    route = AdapterRouting.from_tokens(slots, slots, 4)
    with use_adapter_routing(route):
        y = layer(x.requires_grad_())
    if path.startswith("shared_experts"):
        assert y.is_contiguous() and y.shape == (8, 131, 128)
        assert torch.all(y[0, :, 1] == 1) and torch.all(y[1, :, 1] == -1)
        y = y.sum(0)
    elif path == "q_b_proj":
        assert torch.all(y[:, 1] == 2**-9)
    else:
        assert torch.all(y[:, 0] == 3)
        assert torch.all(y[:, 1] == 0)
    assert torch.all(y[:, 2] == 1 + 2**-7)
    assert torch.equal(y[:, 3], slots + 1)
    (dx,) = torch.autograd.grad(y[:, 2].sum(), x, retain_graph=True)
    assert torch.all(dx[:, 0] == 1)
    y[:, 3].sum().backward()
    assert x.grad is not None and torch.equal(x.grad[:, 0], slots + 1)
    for slot, start, stop in route.spans:
        factors = layer.adapter_for_slot(slot)
        da, db = factors.lora_A.weight.grad, factors.lora_B.weight.grad
        assert da is not None and da[0, 0] == (slot + 1) * (stop - start)
        assert db is not None and db[3, 0] == stop - start


@pytest.mark.gpu(sm=(100, 103))
def test_sampler_zero_scale_boundary() -> None:
    model = nn.Module()
    layer = _base(1024)
    model.o_proj = layer
    with torch.no_grad():
        assert isinstance(layer.weight, BlockScaledTensor)
        layer.weight.blocks[4, 32] = 1
        layer.weight.scales[4, 1] = 247
    model.cuda()
    x = torch.zeros(2, 1024, device="cuda", dtype=torch.bfloat16)
    x[:, 32] = x.new_tensor([448 * 2**-127, 512 * 2**-127])
    assert torch.equal(layer(x)[:, 4], x.new_tensor([3.5, 4]))
    configure_sampler_projections(model, 8)
    assert torch.equal(layer(x)[:, 4], x.new_tensor([0, 4]))
