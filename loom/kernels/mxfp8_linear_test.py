from __future__ import annotations

import pytest
import torch

from ..block_scaled_tensor import BlockScaledTensor
from ..numerics import DType
from .moe.weights.mxfp8_training_test import rounded

pytestmark = pytest.mark.gpu(sm=(100, 103))


def test_frozen_mxfp8_projection() -> None:
    from .mxfp8_linear import FrozenMXFP8Matmul

    torch.manual_seed(54)
    n, k = 576, 160
    with torch.device("cuda"):
        x = torch.randint(-32, 33, (2, 65, k)).bfloat16() / 32
        values = torch.randint(-8, 9, (n, k)).float().to(torch.float8_e4m3fn)
        scales = torch.randint(120, 125, (n, k // 32), dtype=torch.uint8)
    # At 456 the sampler doubles the scale, so the smallest E4M3 subnormal
    # rounds to zero. A peak of 448 still preserves it in the adjacent block.
    x[0, 0] = 0
    x[0, 0, 0], x[0, 0, 32] = 456, 448
    x[0, 0, 1], x[0, 0, 33] = 2**-9, 2**-9
    values[:3] = 0
    values[0, 1], values[1, 33] = 1, 1
    scales[:2] = 127
    # The transpose groups this tiny weight with the 1 in row zero.
    values[2, 1], scales[2, 0] = 2**-9, 117
    weight = BlockScaledTensor(values, scales, format=DType.MXFP8)

    y = FrozenMXFP8Matmul.apply(x.requires_grad_(), weight, None)
    qx = rounded(x.detach().flatten(0, 1), 1, 32)
    w = values.float() * (scales.float() - 127).exp2().repeat_interleave(32, 1)
    assert torch.equal(y, (qx @ w.T).bfloat16().view_as(y))
    assert y[0, 0, 0] == 0 and y[0, 0, 1] == 2**-9
    assert torch.equal(y[1, :1], FrozenMXFP8Matmul.apply(x[1, :1], weight, None))
    dy = torch.randn_like(y)
    dy[0, 0] = 0
    dy[0, 0, 2] = 1
    (dx,) = torch.autograd.grad(y, x, dy)
    assert dx[0, 0, 1] == 0
    qdy = rounded(dy.flatten(0, 1), 1, 32)
    assert torch.equal(dx, (qdy @ rounded(w, 32, 1)).bfloat16().view_as(dx))


@pytest.mark.parametrize(
    "weight_dtype,shape,wide",
    [
        (torch.bfloat16, (3, 77), False),
        (torch.float32, (1, 1), False),
        (torch.bfloat16, (3, 77), True),
    ],
)
def test_mxfp8_linear(
    weight_dtype: torch.dtype, shape: tuple[int, int], wide: bool
) -> None:
    from .mxfp8_linear import mxfp8_linear

    torch.manual_seed(123)
    x = torch.randn(*shape, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(160, 96, device="cuda", dtype=weight_dtype, requires_grad=True)
    if wide:
        w.grad_dtype = torch.float32
    dy = torch.randn(*shape, 320, device="cuda", dtype=x.dtype)[..., ::2]
    y = mxfp8_linear(x, w)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    assert y.shape == dy.shape and y.dtype == dx.dtype == x.dtype
    assert dw.shape == w.shape and dw.dtype == w.grad_dtype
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
    from .blockscaled.mxfp8 import activation_parts
    from .rounding import RoundingKey

    # 456 rounds stochastically and gives every group the same scale. One
    # 32×128 tile must consume Philox words in the same order as four 32×32s.
    def codes(rows: int, cols: int) -> torch.Tensor:
        x = torch.full((rows, cols), 456.0, device="cuda", dtype=torch.bfloat16)
        h, _, v, _ = activation_parts(x, None, True, True, RoundingKey(42, x.device))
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
