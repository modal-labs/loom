from __future__ import annotations

from pathlib import Path
from typing import TypedDict, Unpack

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom._testing import run_cpu_workers
from loom.layers import MoEActivation, MoEPlan, build_moe_plan, run_moe
from loom.layers.moe import reduce_shared_lora_grads

from ..kernels.moe._testing import reference_moe


def _weights(
    adapters: int, experts: int, hidden: int, inner: int, rank: int, device: str
) -> tuple[Tensor, ...]:
    shapes = ((rank, hidden), (experts, inner, rank)) * 2 + (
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


@pytest.mark.parametrize("activation", [a for a in MoEActivation if a.gated])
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
    opts = _MoEOptions(gate_up_bias=bg, down_bias=bd)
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
    "bad_slots, message",
    [
        (torch.tensor([0.0]), "adapter_slots"),
        (torch.tensor([-1]), "inside"),
        (torch.tensor([3]), "inside"),
        (torch.ones(1, 1, dtype=torch.int32), "adapter_slots"),
        (torch.tensor([0, 1, 0]), "sorted"),
    ],
)
def test_mixed_rejects_invalid_slot_map(bad_slots: Tensor, message: str) -> None:
    rows = len(bad_slots)
    with pytest.raises(ValueError, match=message):
        run_moe(
            build_moe_plan("cpu"),
            torch.ones(rows, 2),
            torch.zeros(rows, 1, dtype=torch.long),
            torch.ones(rows, 1),
            torch.ones(1, 4, 2),
            torch.ones(1, 2, 2),
            adapter_slots=bad_slots,
            lora=_weights(3, 1, 2, 2, 1, "cpu"),
        )


def test_empty_mixed_routes_preserve_zero_gradients() -> None:
    x = torch.empty(0, 7, requires_grad=True)
    ids = torch.empty(0, 2, dtype=torch.long)
    scores = torch.empty_like(ids, dtype=x.dtype, requires_grad=True)
    gate = torch.randn(3, 10, 7, requires_grad=True)
    down = torch.randn(3, 7, 5, requires_grad=True)
    lora = _weights(2, 3, 7, 5, 3, "cpu")
    slots = torch.empty(0, dtype=torch.long)
    plan = build_moe_plan("cpu")
    out = run_moe(plan, x, ids, scores, gate, down, lora=lora, adapter_slots=slots)
    assert out.shape == x.shape
    grads = torch.autograd.grad(out.sum(), (x, scores, gate, down, *lora))
    assert all(not grad.count_nonzero() for grad in grads)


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


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("rank", [5, 32])
def test_mixed_down_b_matches_expanded_bank(rank: int) -> None:
    from loom.kernels.grouped_linear import grouped_linear, shared_adapter_linear

    torch.manual_seed(94)
    experts, adapters, hidden = 4, 3, 256
    cu = torch.tensor(
        [0, 5, 5, 8, 13, 25, 25, 29, 48, 80, 80, 120, 129],
        dtype=torch.int32,
        device="cuda",
    )
    x = torch.randn(129, rank, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(adapters, hidden, rank, device="cuda", requires_grad=True)
    dy = torch.randn(len(x), hidden, dtype=x.dtype, device=x.device)
    expanded = w.expand(experts, *w.shape).flatten(0, 1)
    ref = grouped_linear(x, expanded, cu[1:], use_cute=True)
    expected = torch.autograd.grad(ref, (x, w), dy)

    def check_saved(t: Tensor) -> Tensor:
        if t.ndim >= 3:
            assert t.untyped_storage().nbytes() <= adapters * hidden * max(rank, 8) * 2
        return t

    with torch.autograd.graph.saved_tensors_hooks(check_saved, lambda t: t):
        actual = shared_adapter_linear(x, w, cu)
    # CUDA graphs use a single FP32 staging buffer for successive layers.
    with torch.no_grad():
        w.zero_()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, w), dy), expected, rtol=0, atol=0
    )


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
