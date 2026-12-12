"""Compare actual all-to-all forward and backward to an independent per-token oracle."""

import torch
from torch import distributed as dist
from torch.nn import functional as F

from loom.layers.moe import routed_moe, reduce_shared_lora_grads


def _one(x, gate, down, factors, reduced=None):
    pre = F.linear(x, gate)
    g, u = pre[..., ::2], pre[..., 1::2]
    if factors is not None:
        ga, gb, ua, ub, da, db = factors
        rg, ru = (
            (F.linear(x, ga), F.linear(x, ua))
            if reduced is None
            else reduced.chunk(2, -1)
        )
        g, u = g + F.linear(rg, gb), u + F.linear(ru, ub)
    z = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    y = F.linear(z, down)
    if factors is not None:
        y = y + F.linear(F.linear(z, da), db)
    return y


def _for_expert(factors, expert):
    if factors is None:
        return None
    return tuple(v[expert] if n in (1, 3, 4) else v for n, v in enumerate(factors))


def _local(rows, ends, gate, down, *, lora, shared_reduced, activation):
    assert activation == "softcapped_swiglu"
    results = []
    start = 0
    for e, end in enumerate(ends.tolist()):
        reduced = shared_reduced[start:end] if shared_reduced is not None else None
        results.append(
            _one(rows[start:end], gate[e], down[e], _for_expert(lora, e), reduced)
        )
        start = end
    return torch.cat(results)


def _worker(rank, path):
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(17)
        e, h, i, r = 4, 8, 6, 2

        def w(*shape):
            return (torch.randn(shape) * 0.2).requires_grad_()

        x = w(2, 3, h)
        scores = w(2, 3, 2)
        ids = torch.tensor([[[0, 2], [2, 0], [2, 3]], [[3, 0], [2, 3], [0, 3]]])
        gate, down = w(e, 2 * i, h), w(e, h, i)
        factors = (w(r, h), w(e, i, r), w(r, h), w(e, i, r), w(e, r, i), w(h, r))
        dy = torch.randn_like(x)

        def local_leaf(t):
            return t.detach().clone().requires_grad_()

        sl = slice(2 * rank, 2 * rank + 2)
        for adapters, schedule, one_destination in [
            (False, "serial", False),
            (True, "serial", False),
            (True, "serial", True),
            (True, "packed", False),
            (True, "packed", True),
        ]:
            routes = ids % 2 if one_destination else ids
            y = torch.stack(
                [
                    sum(
                        _one(
                            x[p, t],
                            gate[n],
                            down[n],
                            _for_expert(factors, n) if adapters else None,
                        )
                        * scores[p, t, k]
                        for k, n in enumerate(routes[p, t])
                    )
                    for p in range(2)
                    for t in range(3)
                ]
            ).reshape_as(x)
            grads = torch.autograd.grad(
                y, (x, scores, gate, down, *(factors if adapters else ())), dy
            )
            xx, ss, gg, ww = map(
                local_leaf, (x[rank], scores[rank], gate[sl], down[sl])
            )
            ff = (
                tuple(
                    local_leaf(v[sl] if n in (1, 3, 4) else v)
                    for n, v in enumerate(factors)
                )
                if adapters
                else None
            )
            got = routed_moe(
                xx,
                routes[rank],
                ss,
                gg,
                ww,
                group=dist.group.WORLD,
                activation="softcapped_swiglu",
                lora=ff,
                local_mlp=_local,
                schedule=schedule,
            )
            got.backward(dy[rank])
            if ff:
                reduce_shared_lora_grads(ff, dist.group.WORLD)
            torch.testing.assert_close(got, y[rank])
            for a, b in zip(
                (xx.grad, ss.grad, gg.grad, ww.grad),
                (grads[0][rank], grads[1][rank], grads[2][sl], grads[3][sl]),
                strict=True,
            ):
                torch.testing.assert_close(a, b)
            for n, (a, b) in enumerate(zip(ff or (), grads[4:], strict=True)):
                torch.testing.assert_close(a.grad, b[sl] if n in (1, 3, 4) else b)
    finally:
        dist.destroy_process_group()


def test_two_rank_routes_match_unsharded_forward_and_grads(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path / "store"),), nprocs=2)
