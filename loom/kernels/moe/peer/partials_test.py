from __future__ import annotations

from functools import partial
from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom.layers.moe import PartialMix
from loom.numerics import DType

_GPUS, _SCALE = 8, 2.5


class _Case(NamedTuple):
    base: Tensor
    rows: Tensor
    down_b: Tensor
    adapters: Tensor
    weights: Tensor
    ids: Tensor
    shared: Tensor
    local: int


def _case(tokens: int, hidden: int, experts: int, topk: int, rank: int) -> _Case:
    torch.manual_seed(731)
    routes = tokens * topk
    ids = torch.rand(tokens, experts).argsort(1)[:, :topk].contiguous()
    ids[0] = torch.arange(topk).flip(0)
    weights = torch.rand(tokens, topk).sort(1, descending=True).values
    case = _Case(
        torch.randn(routes, hidden).bfloat16(),
        torch.randn(routes, rank).bfloat16(),
        # Few significant bits keep the tensor core's FP32 sums exact.
        (torch.randint(-2, 3, (3, hidden, rank)) / 8).bfloat16(),
        torch.randint(3, (tokens,)).sort().values,
        weights / weights.sum(1, keepdim=True),
        ids,
        torch.randn(_GPUS, tokens, hidden).bfloat16(),
        experts // _GPUS,
    )
    case.shared[:, 0] = -0.0
    return case


def _weighted(rows: Tensor, case: _Case, gpu: int) -> Tensor:
    tokens, topk = case.ids.shape
    rows, out = (
        rows.view(tokens, topk, -1),
        rows.new_zeros((tokens, rows.size(1))).float(),
    )
    for k in range(topk):
        term = case.weights[:, k, None].double() * rows[:, k].double()
        mine = case.ids[:, k, None] // case.local == gpu
        out = torch.where(mine, (term + out).float(), out)
    return out


def sampler_reference(case: _Case, *, lora: bool) -> Tensor:
    total = None
    for gpu, shared in enumerate(case.shared):
        routed = _weighted(case.base, case, gpu)
        if lora:
            low = _weighted(case.rows, case, gpu).bfloat16().double()
            b = case.down_b[case.adapters].double()
            routed += torch.einsum("tr,thr->th", low, b).float().bfloat16()
        part = (_SCALE * routed).bfloat16() + shared
        total = part.float() if total is None else total + part.float()
    assert total is not None
    return total.bfloat16()


def ordinary_mixture(case: _Case, *, lora: bool) -> Tensor:
    tokens, topk = case.ids.shape
    y = case.base
    if lora:
        b = case.down_b[case.adapters.repeat_interleave(topk)].float()
        y = y + torch.einsum("tr,thr->th", case.rows.float(), b).bfloat16()
    scores = _SCALE * case.weights[..., None]
    mixed = (scores * y.view(tokens, topk, -1).float()).sum(1).bfloat16()
    return case.shared.float().sum(0).bfloat16() + mixed


def check_merge(
    device: str, lora: bool, adapters: bool, rank: int = 32, hidden: int = 512
) -> None:
    from loom.kernels.moe.peer.partials import merge_partials, rank_sums

    case = _case(
        tokens=37, hidden=hidden, experts=256, topk=8, rank=rank if lora else 8
    )
    if not adapters:
        case.adapters.zero_()
    expected = sampler_reference(case, lora=lora)
    assert not torch.equal(expected, ordinary_mixture(case, lora=lora))
    base, rows, down_b, slots, weights, ids, shared = (t.to(device) for t in case[:-1])
    if adapters:
        slots = slots.repeat_interleave(2)[::2]
    mix, local = PartialMix(shared, _SCALE), case.local
    low = rank_sums(rows, weights, ids, _GPUS, local) if lora else None
    saved = torch.empty_like(base)
    merge = partial(
        merge_partials,
        base,
        weights,
        ids,
        mix,
        local,
        low=low,
        down_b=down_b if lora else None,
        adapters=slots if adapters else None,
    )
    for out in (merge(), merge(saved=saved)):
        assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
    assert torch.equal(saved, base)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    ("lora", "adapters"), [(False, False), (True, False), (True, True)]
)
def test_merge_rounds_like_the_sampler(lora: bool, adapters: bool) -> None:
    check_merge("cuda", lora, adapters)
    if adapters:
        check_merge("cuda", lora, adapters, rank=264)
        for rank in (16, 32):
            check_merge("cuda", lora, adapters, rank=rank, hidden=6144)


def _check_peer(dev: torch.device, *, mixed: bool, save: DType | None) -> None:
    from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.layers import MoEWorkspace, build_moe_plan, run_moe

    group = dist.group.WORLD
    assert group is not None
    rank = dist.get_rank()
    t, k, e, h, i, r = 131 - 21 * rank, 4, 8, 512, 128, 16
    plan = build_moe_plan(
        dev,
        group=group,
        save_preactivation=save,
        peer=MoEWorkspace(
            tokens_per_rank=131,
            topk=k,
            hidden=h,
            experts_per_rank=e,
            lora_rank=r,
            compute=DType.MXFP8,
            mxfp8_training=False,
        ),
    )
    try:
        torch.manual_seed(907 + rank)
        gate_up, down = (
            NativeMXFP8Weight.prepare(
                InklingPackedWeight.quantize(
                    torch.randn(e, n, w, dtype=torch.bfloat16, device=dev) * w**-0.5,
                    "mxfp8",
                )
            )
            for n, w in ((2 * i, h), (h, i))
        )
        shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
        lora = tuple(
            torch.randn((3, *s) if mixed else s, device=dev) * s[-1] ** -0.5
            for s in shapes
        )
        for shared_factor in (lora[0], lora[2], lora[5]):
            dist.broadcast(shared_factor, src=0, group=group)
        ids = torch.rand(t, 2 * e, device=dev).argsort(1)[:, :k]
        scores = torch.rand(t, k, device=dev).softmax(1)
        x = torch.randn(t, h, device=dev, dtype=torch.bfloat16)
        shared = torch.randn(_GPUS, t, h, device=dev, dtype=torch.bfloat16)
        slots = torch.randint(3, (t,), device=dev).sort().values if mixed else None
        dy = torch.randn_like(x)

        def run(sampler: bool) -> tuple[Tensor, ...]:
            leaves = tuple(
                p.clone().requires_grad_() for p in (x, scores, shared, *lora)
            )
            rows, weights, parts, *factors = leaves
            route = partial(
                run_moe,
                plan,
                rows,
                ids,
                gate_up=gate_up,
                down=down,
                lora=tuple(factors),
                adapter_slots=slots,
            )
            if sampler:
                out = route(weights, mix=PartialMix(parts, _SCALE))
            else:
                out = parts.float().sum(0).bfloat16() + route(_SCALE * weights)
            return out.detach(), *torch.autograd.grad(out, leaves, dy)

        ordinary, actual, again = run(False), run(True), run(True)
        for a, b in zip(actual, again, strict=True):
            assert torch.equal(a, b)
        if save is not None:
            assert plan._peer is not None
            plan._peer.replay_down = False
            stored = run(True)
            assert torch.equal(actual[0], stored[0])
            torch.testing.assert_close(actual[2], stored[2], atol=1e-6, rtol=1e-5)
        assert not torch.equal(actual[0], ordinary[0])
        for result in (actual, ordinary):
            dist.all_reduce(result[-1], group=group)
        for n, (a, b) in enumerate(zip(actual, ordinary, strict=True)):
            error = (a.float() - b.float()).norm() / b.float().norm()
            assert error < 0.05, (n, error.item())
        with torch.no_grad():
            scored = run_moe(
                plan,
                x,
                ids,
                scores,
                gate_up,
                down,
                lora=lora,
                adapter_slots=slots,
                mix=PartialMix(shared, _SCALE),
            )
        assert torch.equal(scored, actual[0])
    finally:
        plan.close()


def _worker(rank: int, store: str) -> None:
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
        for mixed in (False, True):
            for save in (None, DType.BF16, DType.MXFP8):
                _check_peer(dev, mixed=mixed, save=save)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_peer_mix_agrees_with_ordinary_gradients(peer_store: str) -> None:
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)
