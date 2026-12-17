from __future__ import annotations

from pathlib import Path
from typing import TypedDict, Unpack

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom._testing import run_cpu_workers
from loom.layers import MoEActivation, MoEPlan, build_moe_plan, run_moe
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.moe import reduce_shared_lora_grads

from ..kernels.moe._testing import reference_moe


def _weights(
    adapters: int, experts: int, hidden: int, inner: int, rank: int, device: str
) -> tuple[Tensor, ...]:
    shapes = (
        (rank, hidden),
        (experts, inner, rank),
        (rank, hidden),
        (experts, inner, rank),
        (experts, rank, inner),
        (hidden, rank),
    )
    return tuple(
        (torch.randn(adapters, *shape, device=device) * 0.2).requires_grad_()
        for shape in shapes
    )


class _MoEOptions(TypedDict, total=False):
    gate_up_bias: Tensor
    down_bias: Tensor


def _separate_calls(
    plan: MoEPlan,
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate: Tensor,
    down: Tensor,
    lora: tuple[Tensor, ...],
    slots: Tensor,
    **options: Unpack[_MoEOptions],
) -> Tensor:
    result = torch.zeros_like(x)
    for adapter in range(lora[0].shape[0]):
        tokens = torch.where(slots == adapter)[0]
        if tokens.numel():
            out = run_moe(
                plan,
                x[tokens],
                ids[tokens],
                scores[tokens],
                gate,
                down,
                lora=tuple(w[adapter] for w in lora),
                **options,
            )
            result = result.index_copy(0, tokens, out)
    return result


@pytest.mark.parametrize("activation", list(MoEActivation))
@pytest.mark.parametrize("partial", [False, True])
def test_mixed_outputs_and_gradients_match_separate_calls(
    activation: MoEActivation, partial: bool
) -> None:
    torch.manual_seed(98734)
    e, h, i = 4, 7, 5
    slots = torch.tensor([0, 0, 1, 2, 2], dtype=torch.int32)
    ids = torch.tensor([[3, 0], [0, 2], [3, 2], [2, 0], [3, 0]])
    x = torch.randn(len(ids), h, requires_grad=not partial)
    gate = torch.randn(e, 2 * i, h, requires_grad=not partial)
    down = torch.randn(e, h, i, requires_grad=not partial)
    bg = torch.randn(e, 2 * i, requires_grad=not partial)
    bd = torch.randn(e, h, requires_grad=not partial)
    scores = torch.randn_like(ids, dtype=x.dtype, requires_grad=not partial)
    lora = _weights(4, e, h, i, 3, "cpu")
    if partial:
        for w in lora[:-1]:
            w.requires_grad_(False)
    plan = build_moe_plan(x.device, activation=activation, backend="torch")
    opts = _MoEOptions(
        gate_up_bias=bg,
        down_bias=bd,
    )
    actual = run_moe(
        plan, x, ids, scores, gate, down, lora=lora, adapter_slots=slots, **opts
    )
    expected = _separate_calls(plan, x, ids, scores, gate, down, lora, slots, **opts)
    leaves = [w for w in (x, scores, gate, down, bg, bd, *lora) if w.requires_grad]
    dy = torch.randn_like(x)
    torch.testing.assert_close(actual, expected)
    for leaf, got, want in zip(
        leaves,
        torch.autograd.grad(actual, leaves, dy),
        torch.autograd.grad(expected, leaves, dy),
        strict=True,
    ):
        torch.testing.assert_close(got, want)
        if any(leaf is factor for factor in lora):
            assert torch.count_nonzero(got[3]) == 0  # No tokens used adapter 3.


@pytest.mark.parametrize(
    "bad_slots",
    [
        torch.tensor([0.0]),
        torch.tensor([-1]),
        torch.tensor([3]),
        torch.ones(1, 1, dtype=torch.int32),
    ],
)
def test_mixed_rejects_invalid_slot_map(bad_slots: Tensor) -> None:
    lora = _weights(3, 1, 2, 2, 1, "cpu")
    with pytest.raises(ValueError, match="adapter"):
        run_moe(
            build_moe_plan("cpu"),
            torch.ones(1, 2),
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1),
            torch.ones(1, 4, 2),
            torch.ones(1, 2, 2),
            adapter_slots=bad_slots,
            lora=lora,
        )


def test_mixed_expert_source_rejects_fragmented_adapter_rows() -> None:
    with pytest.raises(ValueError, match="sorted"):
        run_moe(
            build_moe_plan("cpu"),
            torch.ones(3, 2),
            torch.zeros(3, 1, dtype=torch.long),
            torch.ones(3, 1),
            torch.ones(1, 4, 2),
            torch.ones(1, 2, 2),
            lora=_weights(2, 1, 2, 2, 1, "cpu"),
            adapter_slots=torch.tensor([0, 1, 0]),
        )


def test_local_expert_gradients_ignore_neighbor_rank() -> None:
    torch.manual_seed(31)
    e, h, i = 4, 32, 16
    bank = ExpertLoRA(h, i, e, 16, "cpu", num_adapters=2, slot_ranks=(16, 3))
    for name, p in bank.named_parameters():
        if name.endswith("_B"):
            torch.nn.init.normal_(p, std=0.05)
    params = tuple(bank.adapter_for_slot(1).parameters())
    neighbor = tuple(bank.parameters(recurse=False))
    slots = torch.tensor([0] * 13 + [1] * 17)
    rows = torch.randn(len(slots), h, dtype=torch.bfloat16)
    ids = torch.randint(e, (len(slots), 2))
    scores = torch.rand(ids.shape, dtype=rows.dtype)
    gate = torch.randn(e, i * 2, h, dtype=rows.dtype) * 0.07
    down = torch.randn(e, h, i, dtype=rows.dtype) * 0.07
    grad = torch.randn_like(rows)
    plan = build_moe_plan("cpu")

    def run(start: int) -> tuple[Tensor, ...]:
        x, s = rows[start:].requires_grad_(), scores[start:].requires_grad_()
        routing = AdapterRouting.from_tokens(slots[start:], slots[start:], 2)
        with use_adapter_routing(routing):
            factors, assignment = bank.routed_factors(ids[start:], None)
            y = run_moe(
                plan,
                x,
                ids[start:],
                s,
                gate,
                down,
                lora=factors,
                adapter_slots=assignment,
            )
        dx, ds, *dw = torch.autograd.grad(
            y, (x, s, *params, *neighbor), grad[start:], allow_unused=True
        )
        assert all(g is not None for g in dw[: len(params)])
        if start or not bank.rank:
            assert all(g is None for g in dw[len(params) :])
        return y[-17:], dx[-17:], ds[-17:], *dw[: len(params)]

    expected = run(13)
    for rank in (3, 16, 0):
        bank.rank = rank
        torch.testing.assert_close(run(0), expected, rtol=0, atol=0)


def test_single_expert_adapter_keeps_unstacked_factors() -> None:
    bank = ExpertLoRA(32, 16, 4, 3, "cpu")
    factors, slots = bank.routed_factors(torch.tensor([[0, 1]]), None)
    assert slots is None
    assert factors is not None and factors[0] is bank.gate_A


def _mixed_worker(rank: int, store: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        torch.manual_seed(413)
        e, h, i = 4, 5, 7
        slots = torch.tensor([0, 2, 2, 0, 1, 1])
        ids = torch.tensor([[0, 2], [2, 3], [2, 0], [2, 0], [3, 2], [0, 3]])
        x = torch.randn(6, h, requires_grad=True)
        dy = torch.randn_like(x)
        scores = torch.randn(6, 2, requires_grad=True)
        gu = torch.randn(e, 2 * i, h, requires_grad=True)
        down = torch.randn(e, h, i, requires_grad=True)
        lora = _weights(4, e, h, i, 3, "cpu")
        exp = slice(2 * rank, 2 * rank + 2)
        tokens = slice(3 * rank, 3 * rank + 3)
        local = build_moe_plan(x.device, activation="softcapped_swiglu")
        for routes in (ids, ids % 2):
            expected = _separate_calls(local, x, routes, scores, gu, down, lora, slots)
            want = torch.autograd.grad(expected, (x, scores, gu, down, *lora), dy)
            xx, ss, gg, dd = (
                t.detach().requires_grad_()
                for t in (x[tokens], scores[tokens], gu[exp], down[exp])
            )
            factors = tuple(
                (w[:, exp] if j in (1, 3, 4) else w).detach().requires_grad_()
                for j, w in enumerate(lora)
            )
            out = reference_moe(
                local,
                xx,
                routes[tokens],
                ss,
                gg,
                dd,
                group=group,
                lora=factors,
                adapter_slots=slots[tokens],
            )
            out.backward(dy[tokens])
            # Simulate optimizers that accumulate into a strided gradient view.
            old_grad = factors[0].grad
            assert old_grad is not None
            storage = old_grad.new_empty((*old_grad.shape, 2))
            view = storage[..., 0]
            view.copy_(old_grad)
            factors[0].grad = view
            reduce_shared_lora_grads(factors, group)
            assert factors[0].grad is view
            torch.testing.assert_close(out, expected[tokens])
            for w, v in zip(
                (xx, ss, gg, dd),
                (want[0][tokens], want[1][tokens], want[2][exp], want[3][exp]),
                strict=True,
            ):
                torch.testing.assert_close(w.grad, v)
            for j, w in enumerate(factors):
                torch.testing.assert_close(
                    w.grad, want[4 + j][:, exp] if j in (1, 3, 4) else want[4 + j]
                )
    finally:
        dist.destroy_process_group()


def test_mixed_ep_routes_adapter_slots(tmp_path: Path) -> None:
    run_cpu_workers(_mixed_worker, str(tmp_path / "mixed"))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("rank", [5, 133])
def test_mixed_native_cute_with_bias_and_odd_rank(rank: int) -> None:
    torch.manual_seed(42)

    def w(*shape: int) -> Tensor:
        return (
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.1
        ).requires_grad_()

    t, e, h, i = 137, 4, 256, 128
    x, scores, gate, down = w(t, h), w(t, 2), w(e, 2 * i, h), w(e, h, i)
    lora = _weights(4, e, h, i, rank, "cuda")
    ids = torch.randint(e - 1, (t, 2), device="cuda")
    slots = torch.randint(3, (t,), device="cuda").sort().values
    plan = build_moe_plan(x.device, backend="cute", activation="clipped_swiglu")
    opts = _MoEOptions(
        gate_up_bias=w(e, 2 * i).detach().float().requires_grad_(),
        down_bias=w(e, h).detach().float().requires_grad_(),
    )
    y = run_moe(
        plan, x, ids, scores, gate, down, lora=lora, adapter_slots=slots, **opts
    )
    ref = _separate_calls(plan, x, ids, scores, gate, down, lora, slots, **opts)
    dy = torch.randn_like(x)
    leaves = (x, scores, gate, down, *lora, opts["gate_up_bias"], opts["down_bias"])
    for actual, expected in zip(
        (y, *torch.autograd.grad(y, leaves, dy)),
        (ref, *torch.autograd.grad(ref, leaves, dy)),
        strict=True,
    ):
        error = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm().clamp_min(1.0e-8)
        assert error < 0.012, error.item()
