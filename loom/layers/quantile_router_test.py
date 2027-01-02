from __future__ import annotations

import pytest
import torch

from . import QuantileRouter
from .quantile_router import RouterBalance


def test_bias_only_changes_selection() -> None:
    router = QuantileRouter(4, 4, 2)
    with torch.no_grad():
        router.weight.copy_(torch.eye(4))
        router.e_score_correction_bias[2] = 1.0
    rows = torch.tensor([[1.0, 0.5, -1.0, 0.0]], requires_grad=True)
    weights, ids = router(rows)
    assert ids.tolist() == [[2, 0]]
    chosen = rows[:, [2, 0]].sigmoid()
    torch.testing.assert_close(weights, chosen / chosen.sum(-1, keepdim=True))
    weights[0, 0].backward()
    assert router.weight.grad is not None
    assert router.weight.grad.abs().sum(-1).nonzero().flatten().tolist() == [0, 2]
    assert router.e_score_correction_bias.grad is None


def test_ties_and_checkpoint_precision() -> None:
    router = QuantileRouter(8, 8, 3)
    router.e_score_correction_bias[[1, 3, 4, 5]] = 0.123456
    bias = router.e_score_correction_bias.clone()
    router.bfloat16()
    assert router.weight.dtype == torch.bfloat16
    assert router.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(router.e_score_correction_bias, bias)
    assert set(router.state_dict()) == {"weight", "e_score_correction_bias"}
    rows = torch.randn(129, 8, dtype=torch.bfloat16)
    rows[5].zero_()
    weights, ids = router(rows)
    assert ids[5].tolist() == [1, 3, 4]
    single, chosen = router(rows[5:6])
    assert torch.equal(single, weights[5:6])
    assert torch.equal(chosen, ids[5:6])


def test_discover_only_trainable_routers() -> None:
    frozen = QuantileRouter(4, 4, 2).requires_grad_(False)
    model = torch.nn.ModuleList([frozen])
    assert RouterBalance.for_model(model) is None
    model.append(QuantileRouter(4, 8, 2))
    balance = RouterBalance.for_model(model)
    assert balance is not None
    assert balance.prepare(None).counts.shape == (1, 8)


def test_masked_quantiles_are_partition_invariant() -> None:
    torch.manual_seed(23)
    routers = [QuantileRouter(8, 8, 2, gain=0.5), QuantileRouter(8, 8, 3, gain=1)]
    bias = torch.linspace(-0.07, 0.07, 8)
    for router in routers:
        with torch.no_grad():
            router.weight.copy_(torch.eye(8))
            router.e_score_correction_bias.copy_(bias)

    balance = RouterBalance(routers)
    rows = torch.randn(8192, 8)
    mask = torch.arange(len(rows)) % 3 != 0
    rows[~mask, 2:] = -100
    with balance.collect(mask):
        for router in routers:
            router(rows)
    balance.accumulate()
    reference = balance.prepare(None)
    balance.clear()
    for router in routers:
        # Forward outside collection (including replay) never contributes.
        router(rows)
    assert not balance.prepare(None).counts.any()

    # Combine a padded microbatch with an unpadded one.
    with balance.collect(mask[:1301]):
        for router in routers:
            router(rows[:1301])
    balance.accumulate()
    with balance.collect(None):
        for router in routers:
            router(rows[1301:][mask[1301:]])
    balance.accumulate()
    update = balance.prepare(None)
    assert torch.equal(update.counts, reference.counts)
    assert torch.equal(update.biases, reference.biases)
    assert all(torch.equal(r.e_score_correction_bias, bias) for r in routers)
    update.apply()
    scores = rows[mask].sigmoid()
    for router, counts in zip(routers, update.counts, strict=True):
        k = router.top_k
        ranked, ids = (scores + bias).topk(k + 1)
        assert torch.equal(counts, torch.bincount(ids[:, :k].flatten(), minlength=8))
        exact = torch.quantile(ranked[:, -1:] - scores, k / 8, dim=0)
        expected = bias.lerp(exact - exact.mean(), router.gain)
        torch.testing.assert_close(
            router.e_score_correction_bias, expected, atol=4e-3 * router.gain, rtol=0
        )


def test_empty_and_repeated_layer_visits() -> None:
    router = QuantileRouter(4, 4, 2)
    bias = torch.linspace(-0.1, 0.1, 4)
    router.e_score_correction_bias.copy_(bias)
    balance = RouterBalance([router])
    rows = torch.randn(7, 4)
    with balance.collect(torch.zeros(len(rows), dtype=torch.bool)):
        router(rows)
    balance.accumulate()
    update = balance.prepare(None)
    update.apply()
    assert not update.counts.any()
    assert torch.equal(router.e_score_correction_bias, bias)
    with balance.collect(None):
        router(rows)
        router(rows)
    balance.accumulate()
    assert balance.prepare(None).counts.sum() == len(rows) * 2 * router.top_k


@pytest.mark.parametrize("column", [0, -1])
def test_invalid_counts_leave_bias_unchanged(column: int) -> None:
    routers = [QuantileRouter(4, 4, 2) for _ in range(2)]
    balance = RouterBalance(routers)
    with balance.collect(None):
        for router in routers:
            router(torch.randn(10, 4))
    balance._stats[-1, 0, column] += 1
    balance.accumulate()
    with pytest.raises(RuntimeError, match="token counts"):
        balance.prepare(None)
    assert all(not r.e_score_correction_bias.any() for r in routers)


@pytest.mark.parametrize(("k", "gain"), [(1, 0.1), (4, 0.1), (2, 0.0), (2, 1.1)])
def test_invalid_config(k: int, gain: float) -> None:
    with pytest.raises(ValueError):
        QuantileRouter(4, 4, k, gain=gain)
