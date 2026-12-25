import pytest
import torch

from loom.kernels.moe.routing.rows import CombineRows, DispatchRows

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    "tokens,k,width", [(0, 8, 4608), (17, 3, 389), (3, 1, 1), (19, 8, 4608)]
)
def test_gather_reductions_and_adjoints(tokens: int, k: int, width: int) -> None:
    from loom.kernels.moe.routing.gather import gather_sum, route_adjoint

    torch.manual_seed(74)
    # Column-strided source views cover gradients from splits and broadcasts.
    rows = torch.randn(tokens * k, 2 * width, device="cuda", dtype=torch.bfloat16)[
        :, 1::2
    ].requires_grad_()
    scores = torch.randn(tokens, 2 * k, device="cuda")[:, ::2].requires_grad_()
    order = torch.randperm(tokens * k, device="cuda")
    inverse = order.argsort()
    dy = torch.randn(tokens, 2 * width, device="cuda", dtype=torch.bfloat16)[:, ::2]
    slots = rows[inverse].reshape(tokens, k, width).float()
    expected = (slots * scores.unsqueeze(-1)).sum(dim=1).bfloat16()
    drows, dscores = torch.autograd.grad(expected, (rows, scores), dy)
    got, got_scores = route_adjoint(dy, rows, order, scores)
    torch.testing.assert_close(got, drows)
    torch.testing.assert_close(got_scores, dscores, rtol=1e-4, atol=5e-5)
    local = gather_sum(rows, inverse, k, scores)
    torch.testing.assert_close(local, expected, rtol=0.008, atol=1e-5)
    # Peer scatter returns rows in slot order, optionally kept for router gradients.
    peer = rows[inverse]
    snapshot = torch.empty_like(peer)
    for saved in (snapshot, None):
        result = gather_sum(peer, None, k, scores, snapshot=saved)
        torch.testing.assert_close(result, local, rtol=0, atol=0)
    torch.testing.assert_close(snapshot, peer, rtol=0, atol=0)
    torch.testing.assert_close(
        gather_sum(rows, inverse, k), slots.sum(dim=1).bfloat16(), rtol=0.008, atol=1e-5
    )


@pytest.mark.parametrize("k,h", [(4, 2880), (8, 2304), (8, 4608)])
def test_dispatch_and_combine_public_autograd(k: int, h: int) -> None:
    torch.manual_seed(41)
    t = 11
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s = torch.randn(t, k, device="cuda", requires_grad=True)
    order = torch.randperm(t * k, device="cuda")
    inv = order.argsort()
    dy = torch.randn_like(x)
    dy_rows = torch.randn(t * k, h, device="cuda", dtype=x.dtype)
    # Native index_select on BF16 can accumulate in BF16, while the route
    # adjoint sums the slots in FP32 before rounding to the input dtype.
    wx = x.float()
    native_wire = wx.index_select(0, order // k)
    combined = (native_wire[inv].reshape(t, k, h) * s.unsqueeze(-1)).sum(1).bfloat16()
    (expected_ds,) = torch.autograd.grad(combined, (s,), dy)
    wire = DispatchRows.apply(x, order // k, inv, k)
    out = CombineRows.apply(wire, order, inv, s)
    dx, ds = torch.autograd.grad((out, wire), (x, s), (dy, dy_rows))
    torch.testing.assert_close(out, combined, rtol=0.008, atol=1e-4)
    torch.testing.assert_close(ds, expected_ds, rtol=1e-4, atol=5e-5)
    # The materialized adjoint of the BF16 wire is rounded before the separate
    # dispatch reduction. Compare against the reference with matching rounding.
    expect_wire_grad = (
        dy_rows
        + (dy.index_select(0, order // k).float() * s.flatten()[order, None]).bfloat16()
    )
    expected_dx = expect_wire_grad[inv].reshape(t, k, h).float().sum(1).bfloat16()
    torch.testing.assert_close(dx, expected_dx)
