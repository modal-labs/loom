"""Check the distributed EP reference against an independent per-token calculation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import distributed as dist
from torch.nn import functional as F

from loom._testing import run_cpu_workers
from loom.layers.moe import build_moe_plan, reduce_shared_lora_grads

from ..kernels.moe._testing import reference_moe


def _one(
    x: torch.Tensor,
    gate: torch.Tensor,
    down: torch.Tensor,
    factors: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor:
    pre = F.linear(x, gate)
    g, u = pre[..., ::2], pre[..., 1::2]
    if factors is not None:
        ga, gb, ua, ub, da, db = factors
        rg, ru = F.linear(x, ga), F.linear(x, ua)
        g, u = g + F.linear(rg, gb), u + F.linear(ru, ub)
    z = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    y = F.linear(z, down)
    if factors is not None:
        y = y + F.linear(F.linear(z, da), db)
    return y


def _for_expert(
    factors: tuple[torch.Tensor, ...] | None, expert: int
) -> tuple[torch.Tensor, ...] | None:
    if factors is None:
        return None
    return tuple(v[expert] if n in (1, 3, 4) else v for n, v in enumerate(factors))


def _worker(rank: int, path: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        torch.manual_seed(17)
        e, h, i, r = 4, 8, 6, 2

        def w(*shape: int) -> torch.Tensor:
            return (torch.randn(shape) * 0.2).requires_grad_()

        x = w(2, 3, h)
        scores = w(2, 3, 2)
        ids = torch.tensor([[[0, 2], [2, 0], [2, 3]], [[3, 0], [2, 3], [0, 3]]])
        gate, down = w(e, 2 * i, h), w(e, h, i)
        factors = (w(r, h), w(e, i, r), w(r, h), w(e, i, r), w(e, r, i), w(h, r))
        dy = torch.randn_like(x)

        def local_leaf(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone().requires_grad_()

        sl = slice(2 * rank, 2 * rank + 2)
        plan = build_moe_plan(x.device, activation="softcapped_swiglu")
        for adapters, routes in ((False, ids), (True, ids), (True, ids % 2)):
            y = torch.stack(
                [
                    torch.stack(
                        [
                            _one(
                                x[p, t],
                                gate[n],
                                down[n],
                                _for_expert(factors, n) if adapters else None,
                            )
                            * scores[p, t, k]
                            for k, n in enumerate(routes[p, t])
                        ]
                    ).sum(dim=0)
                    for p in range(2)
                    for t in range(3)
                ]
            ).reshape_as(x)
            grads = torch.autograd.grad(
                y, (x, scores, *(factors if adapters else (gate, down))), dy
            )
            xx, ss, gg, ww = map(
                local_leaf, (x[rank], scores[rank], gate[sl], down[sl])
            )
            if adapters:
                gg, ww = gg.detach(), ww.detach()
            ff = (
                tuple(
                    local_leaf(v[sl] if n in (1, 3, 4) else v)
                    for n, v in enumerate(factors)
                )
                if adapters
                else None
            )
            got = reference_moe(
                plan, xx, routes[rank], ss, gg, ww, group=group, lora=ff
            )
            got.backward(dy[rank])
            if ff:
                reduce_shared_lora_grads(ff, group)
            torch.testing.assert_close(got, y[rank])
            torch.testing.assert_close(xx.grad, grads[0][rank])
            torch.testing.assert_close(ss.grad, grads[1][rank])
            if ff:
                for n, (a, b) in enumerate(zip(ff, grads[2:], strict=True)):
                    torch.testing.assert_close(a.grad, b[sl] if n in (1, 3, 4) else b)
            else:
                torch.testing.assert_close(gg.grad, grads[2][sl])
                torch.testing.assert_close(ww.grad, grads[3][sl])
    finally:
        dist.destroy_process_group()


def test_two_rank_routes_match_unsharded_forward_and_grads(tmp_path: Path) -> None:
    run_cpu_workers(_worker, str(tmp_path / "store"))


def test_ep_requires_peer_workspace() -> None:
    with pytest.raises(ValueError, match="peer workspace"):
        build_moe_plan("cpu", group=dist.ProcessGroup(0, 2))
