from __future__ import annotations

import pytest
import torch
from torch import Tensor

from .router import gather_scores, softmax_topk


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
