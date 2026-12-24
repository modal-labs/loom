from __future__ import annotations

import pytest
import torch

from .moe.weights.mxfp8_training_test import rounded

pytestmark = pytest.mark.gpu(sm=(100, 103))


@pytest.mark.parametrize(
    "weight_dtype, shape", [(torch.bfloat16, (3, 77)), (torch.float32, (1, 1))]
)
def test_mxfp8_linear(weight_dtype: torch.dtype, shape: tuple[int, int]) -> None:
    from .mxfp8_linear import mxfp8_linear

    torch.manual_seed(123)
    x = torch.randn(*shape, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(160, 96, device="cuda", dtype=weight_dtype, requires_grad=True)
    dy = torch.randn(*shape, 320, device="cuda", dtype=x.dtype)[..., ::2]
    y = mxfp8_linear(x, w)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    assert y.shape == dy.shape and y.dtype == dx.dtype == x.dtype
    assert dw.shape == w.shape and dw.dtype == weight_dtype
    with torch.no_grad():
        assert torch.equal(y, mxfp8_linear(x, w))

    q = rounded(w.detach(), 32, 32)
    rows, grad = x.detach().flatten(0, 1), dy.flatten(0, 1)
    for actual, expected in (
        (y.flatten(0, 1), rounded(rows, 1, 32) @ q.T),
        (dx.flatten(0, 1), rounded(grad, 1, 32) @ q),
        (dw, rounded(grad, 32, 1).T @ rounded(rows, 32, 1)),
    ):
        error = (
            actual.float() - expected.to(actual.dtype).float()
        ).norm() / expected.norm()
        assert error < (1e-3 if actual.dtype == torch.bfloat16 else 3e-5)


def test_dense_stochastic_rounding_preserves_row_major_order() -> None:
    from .mxfp8_linear import _cast
    from .rounding import RoundingKey

    # 456 rounds stochastically and gives every group the same scale. One
    # 32×128 tile must consume Philox words in the same order as four 32×32s.
    def codes(rows: int, cols: int) -> torch.Tensor:
        x = torch.full((rows, cols), 456.0, device="cuda", dtype=torch.bfloat16)
        h, _, v, _ = _cast(x, True, True, RoundingKey(42, x.device))
        assert h is not None and v is not None
        return torch.stack((h.view(torch.uint8), v.view(torch.uint8))).flatten(1)

    wide = codes(32, 128)
    assert not torch.equal(wide[0], wide[1])
    assert torch.equal(wide, codes(128, 32))


def test_stochastic_gradients_replay() -> None:
    from .mxfp8_linear import mxfp8_linear
    from .rounding import RoundingKey

    torch.manual_seed(123)
    x = torch.randn(129, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn_like(x[:128], requires_grad=True)
    dy = torch.randn_like(x)

    def run(seed: int) -> tuple[torch.Tensor, ...]:
        y = mxfp8_linear(x, w, grad_key=RoundingKey(seed, x.device))
        return torch.autograd.grad(y, (x, w), dy)

    for a, b, r in zip(run(42), run(43), run(42), strict=True):
        assert torch.equal(a, r) and not torch.equal(a, b)


@pytest.mark.parametrize(
    "shape", [(1, 1, 128, 128), (2, 65, 576, 160), (3, 0, 64, 128)]
)
def test_frozen_mxfp8(shape: tuple[int, int, int, int]) -> None:
    from ..block_scaled_tensor import BlockScaledTensor
    from ..layers.linear import FP8BlockLinear
    from ..numerics import DType

    b, m, n, k = shape
    torch.manual_seed(54)
    with torch.device("cuda"):
        x = torch.randn(b, m, k, dtype=torch.bfloat16)
        values = (torch.randn(n, k) * 8).to(torch.float8_e4m3fn)
        scales = torch.randint(116, 122, (n, k // 32), dtype=torch.uint8)
        dy = torch.randn(b, m, n * 2, dtype=torch.bfloat16)[..., ::2]
    if m:
        x[0, 0, ::32] = 456
        x[0, 0, 1::32] = 2**-9
        x[0, 0, 2::32] = 448
        values[0] = 0
        values[0, 1] = 1
        scales[0, 0] = 127
    layer = FP8BlockLinear(BlockScaledTensor(values, scales, format=DType.MXFP8))
    y = layer(x.requires_grad_())
    (dx,) = torch.autograd.grad(y, x, dy)
    blocks = x.detach().float().unflatten(-1, (-1, 32))
    scale = (blocks.abs().amax(-1, keepdim=True) / 448).log2().ceil().exp2()
    rounded = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)
    w = (
        values.float().unflatten(-1, (-1, 32))
        * torch.exp2(scales.float() - 127)[..., None]
    ).flatten(-2)
    torch.testing.assert_close(y, (rounded @ w.T).bfloat16(), rtol=0, atol=0)
    assert torch.equal(dx, dy @ w.bfloat16())
    if m:
        assert y[0, 0, 0] == 0
