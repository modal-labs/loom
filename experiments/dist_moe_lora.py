"""Differentiable BF16 effective-weight adapter for the Dist-MoE benchmark."""

import torch


def make_factors(experts, hidden, intermediate, rank, device):
    def sample(shape, std):
        return (torch.randn(shape, device=device) * std).requires_grad_()

    gb, ub = (sample((experts, intermediate, rank), rank**-0.5) for _ in range(2))
    da = sample((experts, rank, intermediate), intermediate**-0.5)
    # The three outer factors have the same value on every expert-parallel rank.
    torch.manual_seed(77)
    ga, ua = (sample((rank, hidden), hidden**-0.5) for _ in range(2))
    db = sample((hidden, rank), rank**-0.5)
    return ga, gb, ua, ub, da, db


def effective_weights(w13, w2, factors, *, interleaved):
    """Decode for this forward, form BF16 W + BA with one final addmm rounding."""
    ga, gb, ua, ub, da, db = (v.to(torch.bfloat16) for v in factors)
    w = w13.dequantize()
    d = w2.dequantize()

    def projection(base, b, a):
        return torch.addmm(base.flatten(0, 1), b.flatten(0, 1), a).reshape_as(base)

    gate = projection(w[:, ::2], gb, ga)
    up = projection(w[:, 1::2], ub, ua)
    gate_up = (
        torch.stack((gate, up), dim=2).reshape_as(w)
        if interleaved
        else torch.cat((gate, up), dim=1)
    )
    down = torch.baddbmm(d, db.expand(d.size(0), -1, -1), da)
    return gate_up, down
