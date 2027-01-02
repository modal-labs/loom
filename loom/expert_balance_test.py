"""Trainer integration for the bias-corrected routers in GLM-5.3-Flash."""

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
from loom.layers.kda import KDA
from loom.load_balancing import ExpertBalanceConfig
from loom.models._testing import process_group
from loom.models.glm5.checkpoint import PRESETS
from loom.models.glm5.model import Glm5
from loom.models.moe import SigmoidRouter
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState

_BALANCE = ExpertBalanceConfig.quantile_balancing(gain=0.5)


@torch.no_grad()
def _model() -> tuple[Glm5, SigmoidRouter]:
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
    model, gate = _model()
    bias = gate.e_score_correction_bias.clone()
    config = TrainingConfig(expert_balance=_BALANCE) if enabled else TrainingConfig()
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
    model, _ = _model()
    model.requires_grad_(False).attach_adapters((LoRAConfig(rank=2),))
    config = TrainingConfig(expert_balance=_BALANCE)
    for unsupported, reason in (
        (model, "LoRA"),
        (build_test_gpt_oss(), "SigmoidRouter"),
    ):
        with pytest.raises(ValueError, match=reason), Trainer(unsupported, config):
            pass


@patch.object(KDA, "forward", _attention)
def test_sft_warmup_preserves_bias() -> None:
    model, gate = _model()
    config = TrainingConfig(expert_balance=_BALANCE)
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
    model, gate = _model()
    config = TrainingConfig(
        activation_checkpointing=ActivationCheckpointing.LAYER,
        expert_balance=_BALANCE,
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
        model, gate = _model()
        config = TrainingConfig(parallelism=layout, expert_balance=_BALANCE)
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
