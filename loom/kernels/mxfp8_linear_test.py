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
    from .rounding_rng import SeedGenerator

    # 456 rounds stochastically and gives every group the same scale. One
    # 32×128 tile must consume Philox words in the same order as four 32×32s.
    def codes(rows: int, cols: int) -> torch.Tensor:
        x = torch.full((rows, cols), 456.0, device="cuda", dtype=torch.bfloat16)
        h, _, v, _ = _cast(x, True, True, SeedGenerator(42, x.device))
        assert h is not None and v is not None
        return torch.stack((h.view(torch.uint8), v.view(torch.uint8))).flatten(1)

    wide = codes(32, 128)
    assert not torch.equal(wide[0], wide[1])
    assert torch.equal(wide, codes(128, 32))


def test_stochastic_gradients_replay() -> None:
    from .mxfp8_linear import mxfp8_linear
    from .rounding_rng import SeedGenerator

    torch.manual_seed(123)
    rng = SeedGenerator(42, "cuda")
    x = torch.randn(129, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn_like(x[:128], requires_grad=True)
    dy = torch.randn_like(x)

    def run() -> tuple[torch.Tensor, ...]:
        y = mxfp8_linear(x, w, grad_rng=rng)
        return torch.autograd.grad(y, (x, w), dy)

    before = rng.state_dict()
    first = run()
    assert rng.state_dict()["block_offset"] == 2 * 160 * 128 // 16
    second = run()
    rng.load_state_dict(before)
    replay = run()
    for a, b, r in zip(first, second, replay, strict=True):
        assert torch.equal(a, r) and not torch.equal(a, b)
