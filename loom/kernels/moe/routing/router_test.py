from __future__ import annotations

import pytest
import torch
from torch import Tensor

from .router import gather_scores, router_projection, sigmoid_topk, softmax_topk


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    ("width", "experts"), [(512, 8), (513, 8), (5120, 384), (3584, 896), (4096, 288)]
)
@pytest.mark.parametrize("trainable", [False, True])
def test_router_projection_across_pack_sizes(
    width: int, experts: int, trainable: bool
) -> None:
    torch.manual_seed(629)
    x = torch.randn(
        4299, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    weight = torch.randn(experts, width, device="cuda", dtype=x.dtype) * width**-0.5
    weight.requires_grad_(trainable)
    dy = torch.randn(len(x), experts, device="cuda")
    bias = torch.randn(experts, device="cuda")
    part = slice(4055, 4168)

    def run(rows: Tensor) -> tuple[Tensor, ...]:
        logits = router_projection(rows, weight)
        result = sigmoid_topk(rows, weight, bias, 4)
        if trainable:
            assert result.scores is not None and not result.scores.requires_grad
            assert torch.equal(result.scores, logits.detach().sigmoid() + bias)
            assert torch.equal(result.ids, result.scores.topk(4, sorted=False).indices)
        else:
            assert result.scores is None
        return logits, result.chosen, result.ids

    full, single = run(x), run(x[part])
    torch.testing.assert_close(tuple(t[part] for t in full), single, atol=0, rtol=0)
    reference = x.float() @ weight.float().T
    torch.testing.assert_close(full[0], reference, atol=2e-5, rtol=2e-5)
    inputs = (x, weight) if trainable else (x,)
    torch.testing.assert_close(
        torch.autograd.grad(full[0], inputs, dy),
        torch.autograd.grad(reference, inputs, dy),
    )


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(("experts", "k"), [(256, 8), (512, 10)])
def test_route_order_and_adjoint(experts: int, k: int) -> None:
    torch.manual_seed(13)
    logits = torch.randn(257, experts, device="cuda", dtype=torch.bfloat16)
    logits[0] = 0
    logits[1:32].round_()
    logits[32:64] *= 100
    logits.requires_grad_()
    dy = torch.randn_like(logits[:, :k])

    def run(fast: bool) -> tuple[Tensor, Tensor, Tensor]:
        if fast:
            p, ids = softmax_topk(logits, k)
        else:
            p, ids = logits.softmax(-1, dtype=torch.float32).topk(k)
        scores = (p / p.sum(1, keepdim=True)).bfloat16()
        order = ids.argsort(dim=1)
        y = gather_scores(scores, order) if fast else scores.gather(1, order)
        (dx,) = torch.autograd.grad(y, logits, dy)
        return ids, y, dx

    torch.testing.assert_close(run(True), run(False), atol=0, rtol=0)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    ("width", "experts", "k"), [(2048, 96, 6), (4096, 288, 8), (7168, 896, 16)]
)
@pytest.mark.parametrize("trainable", [False, True])
def test_sigmoid_router_replay(
    width: int, experts: int, k: int, trainable: bool
) -> None:
    from torch.utils.checkpoint import checkpoint

    from loom.models.moe import LayerRouting, SigmoidRouter

    torch.manual_seed(452)
    router = SigmoidRouter(width, experts, k, 2.5).cuda()
    router.weight = torch.nn.Parameter(
        torch.randn(experts, width, dtype=torch.bfloat16, device="cuda") * width**-0.5,
        requires_grad=trainable,
    )
    # Ties with negative corrected scores and nonuniform, unbiased probabilities.
    router.e_score_correction_bias.fill_(-1.5)
    x = torch.randn(257, width, dtype=torch.bfloat16, device="cuda")
    x[0].zero_()
    x[1:32].mul_(100)
    x.requires_grad_()
    p = router_projection(x, router.weight).sigmoid()
    ids = (p + router.e_score_correction_bias).topk(k, sorted=False).indices
    chosen = p.gather(1, ids)
    ref = chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * 2.5
    upstream = torch.randn_like(ref)
    inputs = (x, router.weight) if trainable else (x,)
    expected = torch.autograd.grad(ref, inputs, upstream)
    routes = LayerRouting()
    scores, actual = checkpoint(router, x, routes, use_reentrant=False)
    assert torch.equal(actual, ids) and torch.equal(scores, ref)
    # Changing the choice bias must leave checkpoint replay unaffected.
    router.e_score_correction_bias.normal_()
    grads = torch.autograd.grad(scores, inputs, upstream)
    torch.testing.assert_close(grads, expected, rtol=0, atol=0)
    assert routes.experts is not None and not routes.experts[0].requires_grad
