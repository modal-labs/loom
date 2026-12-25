"""Check local and peer-addressed writes on both expert-weight orientations."""

from __future__ import annotations

import pytest
import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.blockscaled import prepare_weight


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize(
    "transpose,with_bias,with_residual",
    [
        (False, False, False),
        (True, False, False),
        (False, True, True),
        (True, False, True),
    ],
)
def test_projection_empty_experts_and_orientations(
    transpose: bool,
    with_bias: bool,
    with_residual: bool,
) -> None:
    pytest.importorskip("quack")
    from quack.gemm_config import default_config

    from loom.kernels.moe.cute_mlp import _project
    from loom.kernels.moe.peer.projection import project

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(767)
    m, n, k, e = 263, 376, 256, 4
    rows = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    w = (
        torch.randn(e, k, n, device=device, dtype=rows.dtype).mT
        if transpose
        else torch.randn(e, n, k, device=device, dtype=rows.dtype)
    )
    cu = torch.tensor([0, 0, 13, 13, m], device=device, dtype=torch.int32)
    out = rows.new_empty((m, n))
    bias = torch.randn(e, n, device=device, dtype=rows.dtype) if with_bias else None
    residual = (
        torch.randn(m, n, device=device, dtype=rows.dtype) if with_residual else None
    )
    ref = _project(rows, w.mT, cu, default_config(device))
    if bias is not None:
        ref = ref + bias.repeat_interleave(cu.diff(), dim=0, output_size=m)
    if residual is not None:
        ref = ref + residual
    project(rows, w.mT, cu, out, residual=residual, bias=bias)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(("rows", "hidden"), [(271, 96), (32769, 384)])
def test_mxfp8_input_grad_scatter(rows: int, hidden: int) -> None:
    from loom.kernels.moe.peer.projection import project

    torch.manual_seed(18469)
    device = torch.device("cuda", torch.cuda.current_device())
    width, experts = 160, 4
    grad = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 0, 59, 199, rows], device=device, dtype=torch.int32)
    base = torch.randn(experts, width, hidden, device=device, dtype=grad.dtype)
    bank = prepare_weight(BlockScaledTensor.quantize(base, "nvfp4"))
    out = grad.new_empty((rows, hidden))
    expected = bank.project_adjoint(grad, cu)
    inputs, weight = bank.adjoint_operands(grad, cu)
    slots = torch.randperm(rows, device=device)
    addresses = out.data_ptr() + slots * (hidden * out.element_size())
    project(inputs, weight, cu, out, pointers=addresses)
    assert torch.equal(out[slots], expected)


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_down_replay_and_weighted_adjoint() -> None:
    from unittest.mock import Mock

    from loom.kernels.moe.down import PeerDown, _down_operands
    from loom.kernels.moe.peer.nvlink import PeerPlan
    from loom.kernels.moe.peer.projection import project
    from loom.kernels.moe.routing.rows import ExpertRoutes

    torch.manual_seed(721)
    m, n, k, e, topk = 263, 160, 352, 4, 3
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(e, n, k, device=x.device, dtype=x.dtype) * k**-0.5
    bank = prepare_weight(BlockScaledTensor.quantize(w, "mxfp8"))
    cu = torch.tensor([0, 0, 59, 199, m], device=x.device, dtype=torch.int32)
    bias = torch.randn(e, n, device=x.device, dtype=x.dtype)
    residual = torch.randn(m, n, device=x.device, dtype=x.dtype)
    out = x.new_empty((m, n))
    packed, weight = _down_operands(x, cu, bank)
    assert isinstance(packed, tuple)
    project(packed, weight, cu, out, residual=residual, bias=bias)
    expected = (
        bank.project(x, cu)
        + bias.repeat_interleave(cu.diff(), 0, output_size=m)
        + residual
    )
    replay = residual.clone()
    project(packed, weight, cu, replay, residual=replay, bias=bias)
    assert torch.equal(replay, expected)
    assert torch.equal(out, expected)

    # A single peer lets us check the complete weighted backward with padded rows.
    dest = torch.randperm(m, device=x.device)[: 75 * topk].view(-1, topk)
    slots = dest.new_full((m,), -1)
    slots[dest] = torch.arange(dest.numel(), device=x.device).view_as(dest)
    weights = torch.rand(dest.shape, device=x.device, dtype=torch.float32)
    route = Mock(
        spec=PeerPlan,
        group=Mock(),
        pointers=torch.tensor([out.data_ptr()], device=x.device),
        weight_pointers=torch.tensor([weights.data_ptr()], device=x.device),
    )
    route.group.size.return_value = 1
    route.return_rows.return_value = out
    route.stage.side_effect = lambda grad, scores: out[: grad.size(0)].copy_(grad)
    plan = Mock(route=route, tokens=dest.size(0), hidden=n, topk=topk, reload=None)
    routes = ExpertRoutes(slots, dest, weights, plan)
    x.requires_grad_()
    residual.requires_grad_()
    y = PeerDown.apply(
        x, residual, weights, bank, bias, cu, routes, None, "swiglu", (), None
    )
    # Each source token now owns contiguous route slots, including cases
    # where the expert's input rows are sparse and the last tile is partial.
    assert torch.equal(out[: dest.numel()], expected[dest.flatten()])
    expected_y = torch.zeros_like(y, dtype=torch.float32)
    for j in range(topk):
        expected_y += expected[dest[:, j]].float() * weights[:, j, None]
    assert torch.equal(y, expected_y.bfloat16())
    grad = torch.randn_like(y)
    dx, dy = torch.autograd.grad(y, (x, residual), grad)
    expected_dy = (grad[slots // topk] * weights.flatten()[slots, None]).to(x.dtype)
    expected_dy[slots < 0] = 0
    assert torch.equal(dy, expected_dy)
    assert torch.equal(dx, bank.project_adjoint(dy, cu))
