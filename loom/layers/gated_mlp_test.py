from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.layers.gated_mlp import gated_mlp
from loom.layers.linear import LoRALinear
from loom.numerics import DType


@pytest.mark.gpu(sm_min=90)
def test_dense_swiglu_lora_replay() -> None:
    torch.manual_seed(29)
    width, inner, rows = 128, 288, 137

    def projection(k: int, n: int) -> LoRALinear:
        base = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        layer = LoRALinear(base.requires_grad_(False), rank=32)
        nn.init.normal_(layer.lora_B.weight, std=0.05)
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
    expected = down(F.silu(gate(x)) * up(x))
    grads = torch.autograd.grad(expected, params, dy)
    saved = []

    def record(value: Tensor) -> Tensor:
        saved.append((value.shape, value.dtype))
        return value

    for dtype in (DType.BF16, DType.MXFP8):
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            out = gated_mlp(x, gate, up, down, save_preactivation=dtype)
        if dtype == DType.MXFP8:
            assert ((rows, 2 * inner), torch.float8_e4m3fn) in saved
            assert ((rows, inner // 16), torch.uint8) in saved
        assert saved.count(((rows, inner), torch.bfloat16)) == (
            2 if dtype == DType.BF16 else 0
        )
        assert (out - expected).float().norm() < 0.01 * expected.float().norm()
        actual = torch.autograd.grad(out, params, dy)
        tolerance = 0.015 if dtype == DType.BF16 else 0.065
        for got, ref in zip(actual, grads, strict=True):
            assert (got - ref).float().norm() < tolerance * ref.float().norm()
