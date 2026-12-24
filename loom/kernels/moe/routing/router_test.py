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
        return router_projection(rows, weight), *sigmoid_topk(rows, weight, bias, 4)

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
@pytest.mark.parametrize(("width", "experts", "k"), [(4096, 288, 8), (7168, 896, 16)])
def test_frozen_sigmoid_router_replay(width: int, experts: int, k: int) -> None:
    from torch.utils.checkpoint import checkpoint

    from loom.models.moe import LayerRouting, SigmoidRouter

    torch.manual_seed(452)
    router = SigmoidRouter(width, experts, k, 2.5).cuda().requires_grad_(False)
    router.weight = torch.nn.Parameter(
        torch.randn(experts, width, dtype=torch.bfloat16, device="cuda") * width**-0.5,
        requires_grad=False,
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
    (expected,) = torch.autograd.grad(ref, x, upstream)
    routes = LayerRouting()
    scores, actual = checkpoint(router, x, routes, use_reentrant=False)
    assert torch.equal(actual, ids) and torch.equal(scores, ref)
    # Changing the choice bias must leave checkpoint replay unaffected.
    router.e_score_correction_bias.normal_()
    (dx,) = torch.autograd.grad(scores, x, upstream)
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)
    assert routes.experts is not None and not routes.experts[0].requires_grad


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm=(100, 103)))]
)
def test_sampler_order_breaks_ties_and_normalizes_by_rank(device: str) -> None:
    from loom.models.moe import LayerRouting, SigmoidRouter

    torch.manual_seed(77)
    width, experts, k = 512, 256, 8
    router = SigmoidRouter(width, experts, k, 2.5).to(device).requires_grad_(False)
    weight = torch.randn(experts // 2, width).repeat_interleave(2, 0) * width**-0.5
    router.weight = torch.nn.Parameter(
        weight.to(device, torch.bfloat16), requires_grad=False
    )
    router.e_score_correction_bias.fill_(-1.5)
    router.sampler_order = True
    x = torch.randn(257, width, device=device).bfloat16()
    x[0], x[1] = torch.nan, 0
    x.requires_grad_()
    routes = LayerRouting()
    scores, ids = router(x, routes)
    assert routes.experts is not None
    chosen = routes.experts[0]

    assert ids[0].tolist() == ids[1].tolist() == list(range(k))
    assert torch.equal(ids[:, 1::2], ids[:, ::2] + 1)
    assert (chosen[1:].diff(dim=1) <= 0).all()
    p = (x.detach()[1:].double() @ router.weight.double().T).sigmoid()
    top = p.topk(k).values
    torch.testing.assert_close(chosen[1:].double(), top, rtol=1e-5, atol=1e-7)

    total = chosen[:, 0]
    for i in range(1, k):
        total = total + chosen[:, i]
    assert torch.equal(scores[1:], (chosen * (1 / total)[:, None])[1:])
    default = chosen / (chosen.sum(1, keepdim=True) + 1e-20)
    assert not torch.equal(scores[1:], default[1:])

    replayed, again = router(x, routes)
    assert torch.equal(again, ids) and torch.equal(replayed[1:], scores[1:])
    if device == "cuda":
        alone, _ = router(x[5:6])
        assert torch.equal(alone, scores[5:6])

    y = x.detach()[1:].double().requires_grad_()
    ref = (y @ router.weight.double().T).sigmoid().gather(1, ids[1:])
    dy = torch.randn_like(scores[1:])
    (expected,) = torch.autograd.grad(ref / ref.sum(1, keepdim=True), y, dy.double())
    (dx,) = torch.autograd.grad(replayed[1:], x, dy)
    assert (dx[1:] - expected).norm() < 0.01 * expected.norm()
