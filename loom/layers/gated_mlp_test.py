from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.gated_mlp import gated_mlp
from loom.layers.linear import LoRALinear
from loom.numerics import DType


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("sizes", [(), (137,), (93, 44), (44, 23, 70)])
def test_dense_swiglu_lora_replay(sizes: tuple[int, ...]) -> None:
    """Compare compressed and BF16 replay with eager LoRA, including skipped targets."""
    torch.manual_seed(29)
    width, inner, rows = 128, 288, 137
    ranks = (0, 8, 32) if sizes else (32,)
    routing = None
    if sizes:
        # CP can see just the last adapter, or a mix of different ranks.
        ids = torch.cat(
            [
                torch.full((n,), i, device="cuda")
                for i, n in enumerate(sizes, len(ranks) - len(sizes))
            ]
        )
        routing = AdapterRouting.from_tokens(ids, ids, len(ranks))

    def projection(k: int, n: int) -> LoRALinear:
        base = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        layer = LoRALinear(base.requires_grad_(False), rank=32, num_adapters=len(ranks))
        for slot, rank in enumerate(ranks):
            factors = layer.adapter_for_slot(slot)
            factors.rank = rank
            nn.init.normal_(factors.lora_B.weight, std=0.05)
        return layer

    gate, up = projection(width, inner), projection(width, inner)
    down = projection(inner, width)
    x = torch.randn(
        1, rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    params = (
        x,
        *(p for p in nn.ModuleList([gate, up, down]).parameters() if p.requires_grad),
    )
    with use_adapter_routing(routing):
        expected = down(F.silu(gate(x)) * up(x))
    grads = torch.autograd.grad(expected, params, dy, allow_unused=True)
    saved = []

    def record(value: Tensor) -> Tensor:
        saved.append((value.shape, value.dtype))
        return value

    for dtype in (DType.BF16, DType.MXFP8):
        saved.clear()
        with (
            use_adapter_routing(routing),
            torch.autograd.graph.saved_tensors_hooks(record, lambda x: x),
        ):
            out = gated_mlp(x, gate, up, down, save_preactivation=dtype)
        if dtype == DType.MXFP8:
            assert ((rows, 2 * inner), torch.float8_e4m3fn) in saved
            assert ((rows, inner // 16), torch.uint8) in saved
        assert saved.count(((rows, inner), torch.bfloat16)) == (
            2 if dtype == DType.BF16 else 0
        )
        # A saved view of any span would retain the whole wide activation.
        assert not any(((n, inner), torch.bfloat16) in saved for n in sizes if n < rows)
        assert (out - expected).float().norm() < 0.01 * expected.float().norm()
        actual = torch.autograd.grad(out, params, dy, allow_unused=True)
        tolerance = 0.015 if dtype == DType.BF16 else 0.065
        for got, ref in zip(actual, grads, strict=True):
            if ref is None:
                assert got is None
            else:
                assert got is not None
                assert (got - ref).float().norm() < tolerance * ref.float().norm()


@pytest.mark.gpu(sm_min=90)
def test_dense_swiglu_replays_trainable_down_input() -> None:
    torch.manual_seed(31)
    width, inner, rows = 128, 288, 137
    gate, up, down = (
        nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        for k, n in ((width, inner), (width, inner), (inner, width))
    )
    x = torch.randn(
        1, rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    params = (x, gate.weight, up.weight, down.weight)
    expected = down(F.silu(gate(x)) * up(x))
    grads = torch.autograd.grad(expected, params, dy)
    saved = []

    def record(value: Tensor) -> Tensor:
        saved.append((value.shape[-2:], value.dtype))
        return value

    for dtype in (DType.BF16, DType.MXFP8):
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            out = gated_mlp(x, gate, up, down, save_preactivation=dtype)
        # Only gate and up may keep a wide BF16 save.
        assert saved.count(((rows, inner), torch.bfloat16)) == (
            2 if dtype == DType.BF16 else 0
        )
        assert (out - expected).float().norm() < 0.01 * expected.float().norm()
        tolerance = 0.015 if dtype == DType.BF16 else 0.065
        for got, ref in zip(torch.autograd.grad(out, params, dy), grads, strict=True):
            assert (got - ref).float().norm() < tolerance * ref.float().norm()
