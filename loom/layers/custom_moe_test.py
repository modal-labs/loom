"""Route a custom ungated kernel, with (up, down) LoRA, like the built-in experts."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch import distributed as dist
from torch.nn import functional as F

from loom._testing import run_cpu_workers
from loom.kernels.moe.grouped_linear import grouped_linear
from loom.kernels.moe.torch_mlp import ReloadableWeight, reference_projection
from loom.layers.mixed_lora import validate_mixed_lora
from loom.layers.moe import (
    MoEWorkspace,
    build_moe_plan,
    reduce_shared_lora_grads,
    run_moe,
)

Factors = tuple[Tensor, ...]


def _relu2_experts(
    rows: Tensor,
    ends: Tensor,
    up: Tensor | ReloadableWeight,
    down: Tensor | ReloadableWeight,
    *,
    lora: Factors | None,
    shared_reduced: Tensor | None,
    activation: str,
    adapter_ends: Tensor | None = None,
    banks: list[type] | None = None,
) -> Tensor:
    if banks is not None:
        banks += [type(up), type(down)]
    pre = reference_projection(rows, up, ends)
    if lora is None:
        return reference_projection(pre.relu().square(), down, ends)
    assert shared_reduced is not None
    _, up_b, down_a, down_b = lora
    groups = ends
    if adapter_ends is not None:
        up_b, down_a = (w.transpose(0, 1).flatten(0, 1) for w in (up_b, down_a))
        down_b = down_b.unsqueeze(0).expand(ends.numel(), *down_b.shape).flatten(0, 1)
        groups = adapter_ends
    act = (pre + grouped_linear(shared_reduced, up_b, groups)).relu().square()
    low = grouped_linear(act, down_a, groups)
    delta = (
        F.linear(low, down_b.to(low.dtype))
        if adapter_ends is None
        else grouped_linear(low, down_b, groups)
    )
    return reference_projection(act, down, ends) + delta


def _factors(
    experts: int,
    hidden: int,
    inner: int,
    ranks: Sequence[int],
    device: torch.device | str = "cpu",
) -> list[Factors]:
    """Leaf (up_A, up_B, down_A, down_B) factors for each adapter."""
    return [
        tuple(
            (torch.randn(shape, device=device) * shape[-1] ** -0.5).requires_grad_()
            for shape in (
                (r, hidden),
                (experts, inner, r),
                (experts, r, inner),
                (hidden, r),
            )
        )
        for r in ranks
    ]


def _stack(adapters: Sequence[Factors]) -> Factors:
    """Zero-pad every adapter to the widest rank, as ExpertLoRA does."""
    rank = max(f[0].size(0) for f in adapters)

    def pad(j: int, w: Tensor) -> Tensor:
        extra = rank - w.size(-1 if j % 2 else -2)
        return F.pad(w, (0, extra) if j % 2 else (0, 0, 0, extra))

    return tuple(
        torch.stack([pad(j, f[j]) for f in adapters]) for j in range(len(adapters[0]))
    )


def _oracle(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    up: Tensor,
    down: Tensor,
    adapters: Sequence[Factors | None],
    slots: Sequence[int],
) -> Tensor:
    """Evaluate every route separately with ordinary dense projections."""
    out = []
    for t, row in enumerate(x):
        total = torch.zeros_like(row)
        factors = adapters[slots[t]]
        for k, n in enumerate(ids[t].tolist()):
            pre = F.linear(row, up[n])
            if factors is not None:
                ua, ub, da, db = factors
                pre = pre + F.linear(F.linear(row, ua), ub[n])
            act = pre.relu().square()
            y = F.linear(act, down[n])
            if factors is not None:
                y = y + F.linear(F.linear(act, da[n]), db)
            total = total + scores[t, k] * y
        out.append(total)
    return torch.stack(out)


def _inputs(e: int, h: int, i: int) -> tuple[Tensor, ...]:
    def w(*shape: int) -> Tensor:
        return (torch.randn(shape) * 0.3).requires_grad_()

    ids = torch.tensor([[0, 2], [2, 1], [3, 0], [1, 3], [2, 3], [0, 3]])
    return w(6, h), ids, w(6, 2), w(e, i, h), w(e, h, i)


# Adapter 1 owns no token, so its padded slices must not receive gradients.
_SLOTS = (0, 0, 0, 2, 2, 2)


@pytest.mark.parametrize("mixed", [False, True])
def test_custom_kernel_matches_per_route_oracle(mixed: bool) -> None:
    torch.manual_seed(53)
    e, h, i = 4, 6, 5
    x, ids, scores, up, down = _inputs(e, h, i)
    adapters = _factors(e, h, i, (2, 3, 1))
    plan = build_moe_plan("cpu", local_mlp=_relu2_experts)
    if mixed:
        slots = torch.tensor(_SLOTS)
        out = run_moe(
            plan, x, ids, scores, up, down, lora=_stack(adapters), adapter_slots=slots
        )
        expected = _oracle(x, ids, scores, up, down, adapters, _SLOTS)
    else:
        out = run_moe(plan, x, ids, scores, up, down, lora=adapters[0])
        expected = _oracle(x, ids, scores, up, down, adapters, (0,) * 6)
    torch.testing.assert_close(out, expected)
    leaves = (x, scores, up, down, *(w for f in adapters for w in f))
    dy = torch.randn_like(x)
    for got, want in zip(
        torch.autograd.grad(out, leaves, dy, allow_unused=True),
        torch.autograd.grad(expected, leaves, dy, allow_unused=True),
        strict=True,
    ):
        if want is None:
            assert got is None or not got.any()
        else:
            torch.testing.assert_close(got, want)


def _ep_worker(rank: int, store: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:
        group = dist.group.WORLD
        torch.manual_seed(59)
        e, h, i = 4, 6, 5
        x, ids, scores, up, down = _inputs(e, h, i)
        adapters = _factors(e, h, i, (2, 3, 1))
        dy = torch.randn_like(x)
        tokens, owned = slice(3 * rank, 3 * rank + 3), slice(2 * rank, 2 * rank + 2)
        for mixed in (False, True):
            used = adapters if mixed else adapters[:1]
            slots = _SLOTS if mixed else (0,) * 6
            expected = _oracle(x, ids, scores, up, down, adapters, slots)
            globals_ = (x, scores, up, down, *(w for f in used for w in f))
            want = torch.autograd.grad(expected, globals_, dy, allow_unused=True)
            xx, ss, uu, dd = (
                w.detach().requires_grad_()
                for w in (x[tokens], scores[tokens], up[owned], down[owned])
            )
            # Each rank keeps the shared factors and its own experts' rows.
            local = [
                tuple(
                    (w[owned] if j in (1, 2) else w).detach().clone().requires_grad_()
                    for j, w in enumerate(f)
                )
                for f in used
            ]
            plan = build_moe_plan("cpu", group=group, local_mlp=_relu2_experts)
            out = run_moe(
                plan,
                xx,
                ids[tokens],
                ss,
                uu,
                dd,
                lora=_stack(local) if mixed else local[0],
                adapter_slots=torch.tensor(slots[tokens]) if mixed else None,
            )
            out.backward(dy[tokens])
            for f in local:
                reduce_shared_lora_grads(f, group)
            torch.testing.assert_close(out, expected[tokens])
            got = (xx, ss, uu, dd, *(w for f in local for w in f))
            part = (tokens, tokens, owned, owned) + (
                slice(None),
                owned,
                owned,
                slice(None),
            ) * len(local)
            for leaf, ref, rows in zip(got, want, part, strict=True):
                if ref is None:
                    assert leaf.grad is None or not leaf.grad.any()
                else:
                    torch.testing.assert_close(leaf.grad, ref[rows])
    finally:
        dist.destroy_process_group()


def test_custom_kernel_all_to_all_matches_oracle(tmp_path: Path) -> None:
    run_cpu_workers(_ep_worker, str(tmp_path / "store"))


def test_custom_kernel_opts_into_reloadable_banks() -> None:
    assert build_moe_plan("cpu")._reload_frozen
    plan = build_moe_plan("cpu", local_mlp=_relu2_experts)
    assert plan._custom and not plan._reload_frozen
    plan = build_moe_plan(
        "cpu", local_mlp=_relu2_experts, local_mlp_reloads_frozen=True
    )
    assert plan._custom and plan._reload_frozen


def test_rejects_malformed_and_ungated_factor_tuples() -> None:
    torch.manual_seed(61)
    e, h, i = 4, 6, 4
    x, ids, scores, up, down = _inputs(e, h, i)
    (factors,) = _factors(e, h, i, (2,))
    custom = build_moe_plan("cpu", local_mlp=_relu2_experts)
    for bad in ((*factors, factors[0]), factors[:2]):
        with pytest.raises(ValueError, match="pair per expert projection"):
            run_moe(custom, x, ids, scores, up, down, lora=bad)
    builtin = build_moe_plan("cpu")
    with pytest.raises(ValueError, match="ungated experts need a custom local_mlp"):
        run_moe(builtin, x, ids, scores, up, down, lora=factors)
    slots = torch.zeros(6, dtype=torch.long)
    stacked = _stack([factors, factors])
    with pytest.raises(ValueError, match="ungated experts need a custom local_mlp"):
        run_moe(builtin, x, ids, scores, up, down, lora=stacked, adapter_slots=slots)


@pytest.mark.parametrize("case", ["gate_up_bank", "hidden", "down", "rank", "dtype"])
def test_validate_mixed_lora_rejects_inconsistent_ungated_shapes(case: str) -> None:
    e, h, i, r = 3, 6, 4, 2
    states = torch.zeros(5, h)
    slots = torch.zeros(5, dtype=torch.long)
    up, down = torch.zeros(e, i, h), torch.zeros(e, h, i)
    lora = list(_stack(_factors(e, h, i, (r, r))))
    validate_mixed_lora(states, up, down, tuple(lora), slots)
    if case == "gate_up_bank":
        # Four factors sized for the halves of an interleaved gate/up bank.
        up, down = torch.zeros(e, 2 * i, h), torch.zeros(e, h, i)
    elif case == "hidden":
        lora[0] = lora[0][..., :-1]
    elif case == "down":
        down = torch.zeros(e, h, i + 1)
    elif case == "rank":
        lora[2] = lora[2][:, :, :1]
    else:
        lora[3] = lora[3].long()
    with pytest.raises(ValueError, match="stacked LoRA factors must match"):
        validate_mixed_lora(states, up, down, tuple(lora), slots)


def _check_peer(dev: torch.device) -> None:
    group = dist.group.WORLD
    assert group is not None
    rank = dist.get_rank()
    torch.manual_seed(811 + rank)
    t, k, e, h, i = 131 - 17 * rank, 2, 3, 64, 96

    def bank(n: int, width: int) -> Tensor:
        w = torch.randn(e, n, width, device=dev, dtype=torch.bfloat16)
        return w * width**-0.5

    up, down = bank(i, h), bank(h, i)
    adapters = _factors(e, h, i, (5, 8, 3), dev)
    for factors in adapters:
        for shared in (factors[0], factors[3]):
            dist.broadcast(shared.detach(), src=0, group=group)
    x = torch.randn(t, h, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    scores = torch.rand(t, k, device=dev, requires_grad=True)
    row = torch.arange(t, device=dev)
    routes = {
        "spread": torch.stack(((row + rank) % e, e + row % e), dim=-1).int(),
        # Rank 1 owns none of the routed experts and only executes replicas.
        "one_sided": torch.stack((row % e, (row + 1) % e), dim=-1).int(),
    }
    # Rank 1 has no token for adapter 1, which rank 0 still routes to it.
    slots = (row * (3 - rank) // t) * (1 + rank)
    banks: list[type] = []
    reference = build_moe_plan(
        dev, group=group, backend="torch", local_mlp=_relu2_experts
    )
    prepared = build_moe_plan(
        dev,
        group=group,
        local_mlp=partial(_relu2_experts, banks=banks),
        local_mlp_reloads_frozen=True,
        peer=MoEWorkspace(
            tokens_per_rank=131, topk=k, hidden=h, experts_per_rank=e, lora_rank=8
        ),
    )
    try:
        assert prepared.uses_peer
        for name, ids in routes.items():
            for lora, adapter_slots in (
                (None, None),
                (adapters[0], None),
                (_stack(adapters), slots),
            ):
                used = (
                    ()
                    if lora is None
                    else adapters
                    if lora[0].ndim == 3
                    else adapters[:1]
                )
                leaves = (x, scores, *(w for f in used for w in f))

                def run(peer: bool) -> tuple[Tensor, ...]:
                    y = run_moe(
                        prepared if peer else reference,
                        x,
                        ids,
                        scores,
                        up,
                        down,
                        lora=lora,
                        adapter_slots=adapter_slots,
                    )
                    return y.detach(), *torch.autograd.grad(y, leaves, dy)

                ref, actual = run(False), run(True)
                errors = torch.stack(
                    [
                        (a.float() - b.float()).norm()
                        / b.float().norm().clamp_min(1e-12)
                        for a, b in zip(actual, ref, strict=True)
                    ]
                )
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                case = name, len(used), errors.tolist()
                assert errors[0] < 0.001 and errors.max() < 0.012, case
        # Frozen banks are gathered again in backward, never cloned per layer.
        assert set(banks) == {ReloadableWeight}
    finally:
        prepared.close()


def _peer_worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
        _check_peer(dev)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, sm_min=90)
def test_custom_kernel_peer_matches_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_peer_worker, args=(peer_store,), nprocs=2)
