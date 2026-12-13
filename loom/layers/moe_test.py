"""User-facing local MoE against explicit per-token dense projections."""

import pytest
import torch
from torch.nn import functional as F

from loom.layers import MoEActivation, routed_moe


@pytest.mark.parametrize("activation", list(MoEActivation))
@pytest.mark.parametrize("rank", [0, 3])
def test_routed_moe_local_without_distributed(activation: str, rank: int) -> None:
    torch.manual_seed(7)
    e, h, i = 4, 5, 7

    def w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape) * 0.4).requires_grad_()

    x, gu, down = w(3, h), w(e, 2 * i, h), w(e, h, i)
    bg, bd = w(e, 2 * i), w(e, h)
    ids = torch.tensor([[0, 1], [2, 1], [0, 2]])
    scores = w(*ids.shape)
    factors = (
        (
            w(rank, h),
            w(e, i, rank),
            w(rank, h),
            w(e, i, rank),
            w(e, rank, i),
            w(h, rank),
        )
        if rank
        else None
    )
    y = routed_moe(
        x,
        ids,
        scores,
        gu,
        down,
        activation=activation,
        gate_up_bias=bg,
        down_bias=bd,
        lora=factors,
    )
    result = []
    for t, experts in enumerate(ids):
        outs = []
        for slot, n in enumerate(experts):
            pre = F.linear(x[t], gu[n], bg[n])
            g, u = pre[::2], pre[1::2]
            if factors:
                ga, gb, ua, ub, da, db = factors
                g = g + gb[n] @ (ga @ x[t])
                u = u + ub[n] @ (ua @ x[t])
            if activation is MoEActivation.CLIPPED_SWIGLU:
                g = g.clamp(max=7)
                act = (u.clamp(-7, 7) + 1) * g * torch.sigmoid(1.702 * g)
            elif activation is MoEActivation.SWIGLU:
                act = F.silu(g) * u
            else:
                act = (
                    (4 * torch.tanh(g / 4))
                    * torch.sigmoid(g)
                    * (25 * torch.tanh(u / 25))
                )
            out = F.linear(act, down[n], bd[n])
            if factors:
                out = out + db @ (da[n] @ act)
            outs.append(out * scores[t, slot])
        result.append(torch.stack(outs).sum(dim=0))
    reference = torch.stack(result)
    leaves = (x, scores, gu, down, bg, bd, *(factors or ()))
    dy = torch.randn_like(y)
    torch.testing.assert_close(y, reference)
    for got, want in zip(
        torch.autograd.grad(y, leaves, dy),
        torch.autograd.grad(reference, leaves, dy),
        strict=True,
    ):
        torch.testing.assert_close(got, want)
