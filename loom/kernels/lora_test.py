from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.engine import _deterministic_training

from .grouped_linear import grouped_linear, split_mm
from .lora import lora_linear, weight_gradient


@pytest.mark.gpu
def test_single_bank_preserves_grouped_dtype_under_autocast() -> None:
    x = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(1, 16, 32, device=x.device, dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([32, 64], dtype=torch.int32, device=x.device)
    with torch.autocast("cuda", dtype=torch.float16):
        y = grouped_linear(x, w, ends[1:])
        two = grouped_linear(x, w.expand(2, -1, -1), ends)
        fallback = split_mm(x, w.mT, offs=ends[1:])
    assert y.dtype == two.dtype == fallback.dtype == x.dtype
    torch.testing.assert_close(y, two)
    torch.testing.assert_close(fallback, x @ w[0].T, rtol=0, atol=0)
    y.float().sum().backward()


@pytest.mark.gpu
@_deterministic_training()
def test_lora_gradient_replay_and_forward_policy() -> None:
    torch.manual_seed(164)
    x = torch.randn(
        2, 32768, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    weight = torch.randn(512, 32, device=x.device, dtype=x.dtype, requires_grad=True)
    grad = torch.randn(*x.shape[:-1], len(weight), dtype=x.dtype, device=x.device)
    y = lora_linear(x, weight)
    torch.testing.assert_close(y, F.linear(x, weight), atol=0, rtol=0)
    dx, dw = torch.autograd.grad(y, (x, weight), grad)
    repeat = torch.autograd.grad(lora_linear(x, weight), (x, weight), grad)
    for g, r in zip((dx, dw), repeat, strict=True):
        assert torch.equal(g.view(torch.int16), r.view(torch.int16))
    torch.testing.assert_close(dx, grad @ weight)
    reference = grad.flatten(0, 1).float().T @ x.flatten(0, 1).float()
    torch.testing.assert_close(dw, reference.bfloat16(), rtol=0.01, atol=0.01)
    matmul = torch.backends.cuda.matmul
    assert not matmul.allow_bf16_reduced_precision_reduction_split_k
    with pytest.raises(RuntimeError):
        weight_gradient(grad[0], x[0, :-1])
    assert not matmul.allow_bf16_reduced_precision_reduction_split_k
