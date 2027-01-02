"""Quantile Balancing for sigmoid routers and full training with GLM-5.3-Flash."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._sft import sft_step, warmup
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import PackedDocuments
from loom.expert_balance import (
    _BINS,
    ExpertBalance,
    ExpertBalanceConfig,
    _compiled_bins,
    _histogram_bins,
    _range,
)
from loom.fsdp import local_parameters
from loom.layers.kda import KDA
from loom.models._testing import process_group
from loom.models.glm5.checkpoint import PRESETS
from loom.models.glm5.model import Glm5
from loom.models.inkling2.checkpoint import Inkling2Config
from loom.models.inkling2.moe import _Gate
from loom.models.moe import LayerRouting, SigmoidRouter
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState

_QUANTILE = ExpertBalanceConfig.quantile_balancing()
_DAMPED = ExpertBalanceConfig.quantile_balancing(gain=0.5)


def test_bias_only_changes_selection() -> None:
    router = SigmoidRouter(4, 4, 2, scale=2.5)
    with torch.no_grad():
        router.weight.copy_(torch.eye(4))
        router.e_score_correction_bias[2] = 1.0
    rows = torch.tensor([[1.0, 0.5, -1.0, 0.0]], requires_grad=True)
    weights, ids = router(rows)
    assert sorted(ids[0].tolist()) == [0, 2]
    chosen = rows.gather(1, ids).sigmoid()
    torch.testing.assert_close(weights, 2.5 * chosen / chosen.sum(-1, keepdim=True))
    weights[0, 0].backward()
    assert router.weight.grad is not None
    assert router.weight.grad.abs().sum(-1).nonzero().flatten().tolist() == [0, 2]
    assert router.e_score_correction_bias.grad is None


def test_router_initialization() -> None:
    torch.manual_seed(42)
    router = SigmoidRouter(8, 8, 3, dtype=torch.bfloat16, device="cpu")
    assert router.weight.dtype == torch.bfloat16
    assert router.weight.requires_grad and router.weight.std() > 0
    assert router.e_score_correction_bias.dtype == torch.float32
    assert not router.e_score_correction_bias.requires_grad
    assert not router.e_score_correction_bias.any()
    assert set(router.state_dict()) == {"weight", "e_score_correction_bias"}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_collect_preserves_ties_gradients_and_replay(device: str) -> None:
    torch.manual_seed(42)
    router = SigmoidRouter(8, 8, 3, scale=2.5, device=device)
    router.e_score_correction_bias[[1, 3, 4, 5]] = 0.123456
    rows = torch.randn(129, 8, device=device)
    rows[5].zero_()
    rows.requires_grad_()
    expected, ids = router(rows)
    single, chosen = router(rows[5:6])
    assert torch.equal(single, expected[5:6])
    assert torch.equal(chosen, ids[5:6])
    inputs = rows, router.weight
    gradients = torch.autograd.grad(expected[:, 0].sum(), inputs)
    routes = LayerRouting()
    balance = ExpertBalance([router], _QUANTILE)
    with balance.collect(None):
        forward = router(rows, routes)
    balance.accumulate()
    assert routes.experts is not None
    counts = balance.prepare(None).counts[0]
    assert torch.equal(counts, torch.bincount(ids.flatten(), minlength=8))
    # Replay must reuse the cached IDs even if new selections would differ.
    router.e_score_correction_bias[0] = 10
    for weights, selected in (forward, router(rows, routes)):
        assert torch.equal(selected, ids)
        assert torch.equal(weights, expected)
        actual = torch.autograd.grad(weights[:, 0].sum(), inputs)
        torch.testing.assert_close(actual, gradients, rtol=0, atol=0)


@pytest.mark.gpu
def test_compiled_bins_match_eager_at_boundaries() -> None:
    bias = torch.linspace(-0.1, 0.1, 32, device="cuda")
    low, width = _range(bias)
    cutoff = bias.new_full((_BINS, 1), 0.5)
    edges = cutoff - low - torch.arange(_BINS, device="cuda")[:, None] * width
    # Cover each edge and the adjacent representable scores on either side.
    scores = edges.expand(-1, len(bias)).contiguous()
    for direction in (-torch.inf, torch.inf):
        adjacent = torch.nextafter(scores, torch.full_like(scores, direction))
        values = torch.cat((scores, adjacent))
        thresholds = cutoff.repeat(2, 1)
        assert torch.equal(
            _compiled_bins(bias, values, thresholds),
            _histogram_bins(bias, values, thresholds),
        )


def test_trainable_inkling_gate() -> None:
    config = Inkling2Config(
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    gate = _Gate(config)
    assert set(gate.state_dict()) == {"weight", "bias"}
    assert not gate.weight.requires_grad
    gate.weight.copy_(torch.eye(4)).requires_grad_()
    gate.bias[2] = 0.5
    assert gate.bias in local_parameters(gate, Parallelism(num_gpus=2, fsdp=2))
    balance = ExpertBalance.for_model(gate, _QUANTILE)
    assert balance is not None
    rows = torch.tensor([[[1.0, 0.5, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
    expected = gate(rows)
    with balance.collect(None), torch.autocast("cpu", dtype=torch.bfloat16):
        ids, weights = gate(rows)
    torch.testing.assert_close((ids, weights), expected, rtol=0, atol=0)
    assert weights.dtype == torch.float32
    chosen = rows.sigmoid().gather(-1, ids)
    torch.testing.assert_close(
        weights, config.route_scale * chosen / chosen.sum(-1, keepdim=True)
    )
    weights[..., 0].sum().backward()
    assert gate.weight.grad is not None and gate.weight.grad.any()
    balance.accumulate()
    update = balance.prepare(None)
    assert torch.equal(update.counts[0], torch.bincount(ids.flatten(), minlength=4))
    assert not torch.equal(update.biases[0], gate.bias)
    update.apply()
    assert torch.equal(gate.bias, update.biases[0])


def test_discover_only_trainable_routers() -> None:
    frozen = SigmoidRouter(4, 4, 2).requires_grad_(False)
    model = torch.nn.ModuleList([frozen])
    with pytest.raises(ValueError):
        ExpertBalance.for_model(model, _QUANTILE)
    model.append(SigmoidRouter(4, 8, 2))
    assert ExpertBalance.for_model(model, None) is None
    balance = ExpertBalance.for_model(model, _QUANTILE)
    assert balance is not None
    assert balance.prepare(None).counts.shape == (1, 8)


@pytest.mark.parametrize("config", [_QUANTILE, _DAMPED])
def test_masked_quantiles_are_partition_invariant(config: ExpertBalanceConfig) -> None:
    torch.manual_seed(23)
    routers = [SigmoidRouter(8, 8, k) for k in (2, 3)]
    bias = torch.linspace(-0.07, 0.07, 8)
    for router in routers:
        with torch.no_grad():
            router.weight.copy_(torch.eye(8))
            router.e_score_correction_bias.copy_(bias)

    balance = ExpertBalance(routers, config)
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
        expected = bias.lerp(exact - exact.mean(), config.gain)
        torch.testing.assert_close(
            router.e_score_correction_bias, expected, atol=4e-3 * config.gain, rtol=0
        )


def test_empty_and_repeated_layer_visits() -> None:
    router = SigmoidRouter(4, 4, 2)
    bias = torch.linspace(-0.1, 0.1, 4)
    router.e_score_correction_bias.copy_(bias)
    balance = ExpertBalance([router], _QUANTILE)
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
    routers = [SigmoidRouter(4, 4, 2) for _ in range(2)]
    balance = ExpertBalance(routers, _QUANTILE)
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
        ExpertBalance(
            [SigmoidRouter(4, 4, k)], ExpertBalanceConfig.quantile_balancing(gain=gain)
        )


@torch.no_grad()
def _glm() -> tuple[Glm5, SigmoidRouter]:
    torch.manual_seed(42)
    config = PRESETS["glm-5.3-flash"].config(full_finetuning=True)
    model = Glm5(
        replace(
            config,
            hidden_size=8,
            vocab_size=32,
            pad_token_id=0,
            num_hidden_layers=1,
            first_k_dense_replace=0,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            hc_mult=1,
            linear_attn_config=dict(config.linear_attn_config, num_heads=2, head_dim=4),
        )
    )
    for p in model.full_finetuning_exclusions():
        p.requires_grad_(False)
    for p in model.parameters():
        if p.ndim > 1:
            p.normal_(std=0.2)
    (gate,) = [m for m in model.modules() if isinstance(m, SigmoidRouter)]
    gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, 4))
    return model, gate


# Bypass CUDA-only KDA on CPU, preserving GLM's token redistribution.
def _attention(layer: KDA, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    return layer.o_proj(layer.q_proj(x))


@patch.object(KDA, "forward", _attention)
@pytest.mark.parametrize("enabled", [False, True])
def test_glm_expert_balance_is_opt_in(enabled: bool) -> None:
    model, gate = _glm()
    bias = gate.e_score_correction_bias.clone()
    config = TrainingConfig(expert_balance=_DAMPED) if enabled else TrainingConfig()
    with Trainer(model, config) as trainer:
        scales = []
        with gate.register_forward_hook(
            lambda _m, _args, out: scales.append(out[0].detach().sum(-1))
        ):
            trainer.forward_backward(Microbatch(torch.arange(8)[None]))
        torch.testing.assert_close(scales[0], torch.full((8,), 2.5))
        assert torch.equal(gate.e_score_correction_bias, bias)
        counts = trainer.optim_step().expert_counts
        if enabled:
            assert counts is not None and counts.sum().item() == 16
            assert not torch.equal(gate.e_score_correction_bias, bias)
        else:
            assert counts is None
            assert torch.equal(gate.e_score_correction_bias, bias)


def test_reject_unsupported_or_adapter_training() -> None:
    model, _ = _glm()
    model.requires_grad_(False).attach_adapters((LoRAConfig(rank=2),))
    config = TrainingConfig(expert_balance=_DAMPED)
    for unsupported, reason in (
        (model, "LoRA"),
        (build_test_gpt_oss(), "BalanceableRouter"),
    ):
        with pytest.raises(ValueError, match=reason), Trainer(unsupported, config):
            pass


@patch.object(KDA, "forward", _attention)
def test_sft_warmup_preserves_bias() -> None:
    model, gate = _glm()
    config = TrainingConfig(expert_balance=_DAMPED)
    batch = Microbatch(torch.arange(8)[None], sr_seed=1)
    bias = gate.e_score_correction_bias.clone()
    with Trainer(model, config) as trainer:
        warmup(trainer, [batch])
        assert torch.equal(gate.e_score_correction_bias, bias)
        sft_step(trainer, [batch])
        assert not torch.equal(gate.e_score_correction_bias, bias)
        trainer.forward_backward(batch)
        counts = trainer.optim_step().expert_counts
        assert counts is not None and counts.sum().item() == 16


@patch.object(KDA, "forward", _attention)
def test_balance_at_step_boundaries() -> None:
    model, gate = _glm()
    config = TrainingConfig(
        activation_checkpointing=ActivationCheckpointing.LAYER,
        expert_balance=_DAMPED,
    )
    batch = Microbatch(torch.arange(8)[None], sr_seed=1)
    bias = gate.e_score_correction_bias.clone()
    with Trainer(model, config) as trainer:
        trainer.forward_backward(batch)
        with (
            patch.object(
                trainer.optimizer, "step", side_effect=RuntimeError("failed step")
            ),
            pytest.raises(RuntimeError, match="failed step"),
        ):
            trainer.optim_step()
        assert torch.equal(gate.e_score_correction_bias, bias)

        def fail(grad: Tensor) -> Tensor:
            raise RuntimeError("failed backward")

        trainer.forward_backward(batch)
        with (
            model.lm_head.weight.register_hook(fail),
            pytest.raises(RuntimeError, match="failed backward"),
        ):
            trainer.forward_backward(batch)
        trainer.forward(batch)
        trainer.forward_backward(batch)
        with pytest.raises(ValueError, match="Learning rate"):
            trainer.optim_step(lr=-1)
        # Rejected options keep both successful microbatches. Failed backward,
        # evaluation and layer recomputation contribute no assignments.
        counts = trainer.optim_step().expert_counts
        assert counts is not None and counts.sum().item() == 32

        state = TrainingState(model, trainer.optimizer, step=1)
        saved = deepcopy(state.state_dict())
        trainer.forward_backward(batch)
        expected = trainer.optim_step()
        weights = deepcopy(model.state_dict())
        state.load_state_dict(saved)
        trainer.forward_backward(batch)
        replay = trainer.optim_step()
        torch.testing.assert_close(
            replay.expert_counts, expected.expert_counts, atol=0, rtol=0
        )
        torch.testing.assert_close(model.state_dict(), weights, atol=0, rtol=0)


@patch.object(KDA, "forward", _attention)
def _worker(rank: int, store: str) -> None:
    ids = torch.arange(1, 10)[None]
    batch = Microbatch(ids, ids > 2, PackedDocuments.from_lengths((3, 6), "cpu"))

    def step(layout: Parallelism) -> tuple[Tensor, Tensor]:
        model, gate = _glm()
        config = TrainingConfig(parallelism=layout, expert_balance=_DAMPED)
        with Trainer(model, config) as trainer:
            trainer.forward_backward(batch)
            counts = trainer.optim_step().expert_counts
            assert counts is not None and counts.sum().item() == 18
            return counts, gate.e_score_correction_bias

    # CP pads the documents to 4 and 8 positions, then GLM converts the
    # zigzag shards to contiguous ones. Check which rows contributed.
    expected = step(Parallelism())
    with process_group(rank, store):
        actual = step(Parallelism(num_gpus=2, cp=2, fsdp=2))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_glm_expert_balance_cp_fsdp(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "store").as_uri())
