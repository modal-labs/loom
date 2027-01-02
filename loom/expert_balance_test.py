"""Quantile Balancing across routers, microbatches and context shards."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom import Microbatch, Parallelism, Trainer, TrainingConfig, expert_balance
from loom._sft import sft_step, warmup
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import PackedDocuments
from loom.expert_balance import ExpertBalance, ExpertBalanceConfig
from loom.layers.kda import KDA
from loom.models._testing import process_group
from loom.models.glm5.checkpoint import PRESETS
from loom.models.glm5.model import Glm5
from loom.models.inkling2.checkpoint import PRESETS as INKLING
from loom.models.inkling2.moe import _Gate
from loom.models.moe import LayerRouting, SigmoidRouter
from loom.train import ActivationCheckpointing

_QB = ExpertBalanceConfig.quantile_balancing()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_collection_preserves_ties_weights_and_gradients(device: str) -> None:
    torch.manual_seed(42)
    router = SigmoidRouter(8, 8, 3, scale=2.5, device=device)
    router.e_score_correction_bias[[1, 3, 4, 5]] = 1
    rows = torch.randn(129, 8, device=device)
    rows[0].zero_()
    rows.requires_grad_()
    expected, ids = router(rows)
    chosen = (rows @ router.weight.T).sigmoid().gather(1, ids)
    torch.testing.assert_close(expected, 2.5 * chosen / chosen.sum(-1, keepdim=True))
    inputs = rows, router.weight
    grads = torch.autograd.grad(expected[:, 0].sum(), inputs)
    balance = ExpertBalance([router], _QB)
    routes = LayerRouting()
    with balance.collect(None):
        observed = router(rows, routes)
    # Cached IDs must survive a change in the selection bias.
    router.e_score_correction_bias[0] = 10
    for weights, selected in (observed, router(rows, routes)):
        assert torch.equal(selected, ids) and torch.equal(weights, expected)
        actual = torch.autograd.grad(weights[:, 0].sum(), inputs)
        torch.testing.assert_close(actual, grads, rtol=0, atol=0)


@pytest.mark.gpu
def test_compiled_bins_at_boundaries() -> None:
    bias = torch.linspace(-0.1, 0.1, 32, device="cuda")
    low, width = expert_balance._range(bias)
    cutoff = bias.new_full((expert_balance._BINS, 1), 0.5)
    edges = cutoff - low - torch.arange(len(cutoff), device="cuda")[:, None] * width
    scores = edges.expand(-1, len(bias)).contiguous()
    for direction in (-torch.inf, torch.inf):
        adjacent = torch.nextafter(scores, torch.full_like(scores, direction))
        args = bias, torch.cat((scores, adjacent)), cutoff.repeat(2, 1)
        assert torch.equal(
            expert_balance._compiled_bins(*args), expert_balance._histogram_bins(*args)
        )


@pytest.mark.gpu
def test_compiled_estimate_matches_eager() -> None:
    torch.manual_seed(42)
    bias = torch.randn(4, 37, device="cuda")
    k = torch.arange(2, 6, device="cuda")
    total = torch.randint(
        64, (*bias.shape, expert_balance._BINS + 1), device="cuda", dtype=torch.int32
    )
    # Give each router 37,000 tokens with equal assignment counts per expert.
    total[..., -2] = 37_000 - total[..., :-2].sum(-1)
    total[..., -1] = 1000 * k[:, None]
    total[-1].zero_()
    args = total, bias, k, k.float() / bias.size(1), 0.5
    torch.testing.assert_close(
        expert_balance._compiled_estimate(*args),
        expert_balance._estimate(*args),
        atol=0,
        rtol=0,
    )


@torch.no_grad()
@pytest.mark.parametrize(
    "config", [_QB, ExpertBalanceConfig.quantile_balancing(gain=0.5)]
)
def test_masked_quantiles_across_routers(config: ExpertBalanceConfig) -> None:
    torch.manual_seed(23)
    mini = INKLING["inkling-2-mini"].config
    gate = _Gate(
        replace(mini, hidden_size=8, n_routed_experts=8, num_experts_per_tok=3)
    )
    assert not gate.balance_is_trainable and gate.balance_selection_bias is gate.bias
    gate.weight.requires_grad_()
    router = SigmoidRouter(8, 8, 2)
    assert router.balance_selection_bias is router.e_score_correction_bias
    bias = torch.linspace(-0.07, 0.07, 8)
    for r in (router, gate):
        r.weight.copy_(torch.eye(8))
        r.balance_selection_bias.copy_(bias)
    model = nn.ModuleList([router, gate, SigmoidRouter(8, 4, 2).requires_grad_(False)])
    balance = ExpertBalance.for_model(model, config)
    assert balance is not None
    rows = torch.randn(8192, 8)
    mask = torch.arange(len(rows)) % 3 != 0
    for part in (slice(0, 1301), slice(1301, None)):
        with balance.collect(mask[part]):
            router(rows[part])
            gate(rows[part])
        balance.accumulate()
    with balance.update(None) as counts:
        assert torch.equal(gate.bias, bias)
    scores = rows[mask].sigmoid()
    for r, count in zip((router, gate), counts, strict=True):
        k = r.top_k
        ranked, ids = (scores + bias).topk(k + 1)
        assert torch.equal(count, torch.bincount(ids[:, :k].flatten(), minlength=8))
        exact = torch.quantile(ranked[:, -1:] - scores, k / 8, dim=0)
        expected = bias.lerp(exact - exact.mean(), config.gain)
        torch.testing.assert_close(
            r.balance_selection_bias, expected, atol=4e-3 * config.gain, rtol=0
        )


@pytest.mark.parametrize(("rank", "reason"), [(0, "BalanceableRouter"), (2, "LoRA")])
def test_reject_incompatible_models(rank: int, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        ExpertBalance.for_model(build_test_gpt_oss(lora_rank=rank), _QB)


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
    for p in model.parameters():
        if p.ndim > 1:
            p.normal_(std=0.2)
    (gate,) = [m for m in model.modules() if isinstance(m, SigmoidRouter)]
    gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, 4))
    return model, gate


# Bypass the CUDA-only KDA scan while keeping GLM's token redistribution.
def _attention(layer: KDA, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    return layer.o_proj(layer.q_proj(x))


@patch.object(KDA, "forward", _attention)
@pytest.mark.parametrize("enabled", [False, True])
def test_sft_balance_is_opt_in(enabled: bool) -> None:
    model, gate = _glm()
    config = TrainingConfig(expert_balance=_QB) if enabled else TrainingConfig()
    batch = Microbatch(torch.arange(8)[None], sr_seed=1)
    bias = gate.balance_selection_bias.clone()
    with Trainer(model, config) as trainer:
        warmup(trainer, [batch])
        assert torch.equal(gate.balance_selection_bias, bias)
        sft_step(trainer, [batch])
        assert torch.equal(gate.balance_selection_bias, bias) != enabled
        trainer.forward_backward(batch)
        counts = trainer.optim_step().expert_counts
        if enabled:
            assert counts is not None and counts.sum() == 16
        else:
            assert counts is None


@patch.object(KDA, "forward", _attention)
def test_step_boundaries() -> None:
    model, gate = _glm()
    config = TrainingConfig(
        activation_checkpointing=ActivationCheckpointing.LAYER, expert_balance=_QB
    )
    batch = Microbatch(torch.arange(8)[None], sr_seed=1)
    before = gate.balance_selection_bias.clone()

    def fail(*args: object) -> None:
        raise RuntimeError("injected")

    with Trainer(model, config) as trainer:
        trainer.forward_backward(batch)
        with (
            patch.object(trainer.optimizer, "step", fail),
            pytest.raises(RuntimeError, match="injected"),
        ):
            trainer.optim_step()
        assert torch.equal(gate.balance_selection_bias, before)

        trainer.forward_backward(batch)
        with (
            model.lm_head.weight.register_hook(fail),
            pytest.raises(RuntimeError, match="injected"),
        ):
            trainer.forward_backward(batch)
        trainer.forward(batch)
        trainer.forward_backward(batch)
        with pytest.raises(ValueError, match="Learning rate"):
            trainer.optim_step(lr=-1)
        # Only successful microbatches count, excluding evaluation and replay.
        counts = trainer.optim_step().expert_counts
        assert counts is not None and counts.sum() == 32
        assert not torch.equal(gate.balance_selection_bias, before)


@patch.object(KDA, "forward", _attention)
def _worker(rank: int, store: str) -> None:
    ids = torch.arange(1, 10)[None]
    batch = Microbatch(ids, ids > 2, PackedDocuments.from_lengths((3, 6), "cpu"))

    def step(layout: Parallelism) -> tuple[Tensor, Tensor]:
        model, gate = _glm()
        with Trainer(
            model, TrainingConfig(parallelism=layout, expert_balance=_QB)
        ) as trainer:
            trainer.forward_backward(batch)
            counts = trainer.optim_step().expert_counts
            assert counts is not None and counts.sum() == 18
            return counts, gate.balance_selection_bias

    # CP pads each document and GLM redistributes its rows before routing.
    expected = step(Parallelism())
    with process_group(rank, store):
        actual = step(Parallelism(num_gpus=2, cp=2, fsdp=2))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_glm_expert_balance_cp_fsdp(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "store").as_uri())
