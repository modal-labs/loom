from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import Tensor, nn

from loom import DType, TrainingConfig
from loom.layers.linear import LoRALinear
from loom.models.moe import ExpertBank
from loom.optimizer import (
    AdamW,
    AdamWConfig,
    MuonAdamW,
    MuonAdamWConfig,
    OptimizerConfig,
)
from loom.train import temporary_update, training_optimizer


def _reference(params: list[nn.Parameter]) -> torch.optim.Muon:
    return torch.optim.Muon(
        params, lr=0.01, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
    )


def _check_muon_weight(weight: Tensor, master: Tensor, reference: Tensor) -> None:
    # BF16 baddbmm in the batched update can round differently from addmm
    # in torch.optim.Muon across the five Newton-Schulz iterations.
    torch.testing.assert_close(master, reference, rtol=0, atol=2e-4)
    torch.testing.assert_close(weight, master.bfloat16(), rtol=0, atol=0)


def test_muon_and_adamw_match_fp32_optimizers() -> None:
    torch.manual_seed(7)
    model = nn.ModuleDict(
        {
            "embed": nn.Embedding(8, 4),
            "up": nn.Linear(4, 6),
            "down": nn.Linear(6, 4),
            "norm": nn.LayerNorm(4),
            "lm_head": nn.Linear(4, 8),
        }
    ).bfloat16()
    reference = deepcopy(model).float()
    _, opt = training_optimizer(
        model, torch.device("cpu"), 0.01, optimizer=MuonAdamWConfig()
    )
    matrices = ("up.weight", "down.weight")
    muon = _reference([reference.get_parameter(name) for name in matrices])
    others = [p for name, p in reference.named_parameters() if name not in matrices]
    adam = torch.optim.AdamW(others, lr=0.01, foreach=False)

    opt.step()
    assert not opt.state
    for step in range(4):
        for name, p in model.named_parameters():
            q = reference.get_parameter(name)
            if step == 1 and name == "up.weight":
                p.grad = q.grad = None
            else:
                p.grad = torch.randn_like(p, dtype=torch.float32)
                q.grad = p.grad.float()
        opt.step()
        muon.step()
        adam.step()
        for name, p in model.named_parameters():
            q = reference.get_parameter(name)
            state = dict(opt.state[p])
            master = state.pop("master")
            if name in matrices:
                _check_muon_weight(p, master, q)
                state.pop("step")
                torch.testing.assert_close(state, muon.state[q], rtol=0, atol=0)
            else:
                torch.testing.assert_close(p, q.bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(master, q, rtol=0, atol=0)
                torch.testing.assert_close(state, adam.state[q], rtol=0, atol=0)
    assert opt.state[model.get_parameter("up.weight")]["step"].item() == 3
    assert opt.state[model.get_parameter("down.weight")]["step"].item() == 4


def test_muon_updates_each_expert_and_projection_independently() -> None:
    torch.manual_seed(8)
    bank = ExpertBank(4, 6, 3, dtype=torch.bfloat16, zero=True).requires_grad_()
    _, opt = training_optimizer(
        bank, torch.device("cpu"), 0.01, optimizer=MuonAdamWConfig()
    )
    gate_up, down = bank.gate_up_proj, bank.down_proj

    def split(gate_up: Tensor, down: Tensor) -> list[Tensor]:
        return [*gate_up[:, 0::2], *gate_up[:, 1::2], *down]

    matrices = [nn.Parameter(m.float()) for m in split(gate_up, down)]
    reference = _reference(matrices)
    for _ in range(3):
        gate_up.grad = torch.randn_like(gate_up, dtype=torch.float32)
        down.grad = torch.randn_like(down, dtype=torch.float32)
        for q, grad in zip(matrices, split(gate_up.grad, down.grad), strict=True):
            q.grad = grad.float()
        opt.step()
        reference.step()
        masters = split(opt.state[gate_up]["master"], opt.state[down]["master"])
        for p, master, q in zip(split(gate_up, down), masters, matrices, strict=True):
            _check_muon_weight(p, master, q)


@pytest.mark.gpu
def test_muon_expert_directions_replay() -> None:
    from loom.engine import _deterministic_training
    from loom.optimizer.muon import _direction

    torch.manual_seed(71)
    with _deterministic_training():
        # Exercise both orientations and a tile boundary inside a gate/up bank.
        for shape, gated in (((3, 576, 384), True), ((3, 384, 288), False)):
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            x[0].zero_()
            y = _direction(x, gated)
            assert torch.equal(
                y.view(torch.int16), _direction(x, gated).view(torch.int16)
            )
            assert not y[0].count_nonzero()
            ref = _direction(x.float(), gated)
            assert (y.float() - ref).norm() < 0.02 * ref.norm()


@pytest.mark.parametrize(
    ("config", "lora"),
    [
        (AdamWConfig(), True),
        (AdamWConfig(moment_dtype=DType.BF16), False),
        (MuonAdamWConfig(), False),
    ],
)
def test_optimizer_config_build(config: OptimizerConfig, lora: bool) -> None:
    assert TrainingConfig(optimizer=config).optimizer.supports_lora() is lora
    model = nn.Linear(4, 6, dtype=torch.bfloat16)
    opt = config.build(model, lr=0.01)
    expected = MuonAdamW if isinstance(config, MuonAdamWConfig) else AdamW
    assert type(opt) is expected
    with temporary_update(model, opt) as scratch:
        assert type(scratch) is expected
    model(torch.ones(1, 4, dtype=torch.bfloat16)).sum().backward()
    opt.step()
    assert opt.state[model.weight]["step"] == 1


def test_muon_rejects_lora() -> None:
    model = nn.Sequential(LoRALinear(nn.Linear(4, 6), rank=2))
    with pytest.raises(ValueError, match="MuonAdamW requires full fine-tuning"):
        training_optimizer(
            model, torch.device("cpu"), 0.01, optimizer=MuonAdamWConfig()
        )


def test_tied_embedding_stays_on_adamw_and_zero_matrix_is_finite() -> None:
    embed = nn.Embedding(6, 4)
    tied = nn.Linear(4, 6, bias=False)
    tied.weight = embed.weight
    hidden = nn.Linear(4, 4, bias=False)
    model = nn.ModuleList([embed, tied, hidden])
    _, opt = training_optimizer(
        model, torch.device("cpu"), 1e-5, optimizer=MuonAdamWConfig()
    )
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    before = hidden.weight.detach().clone()
    opt.step()
    assert "exp_avg_sq" in opt.state[tied.weight]
    assert "momentum_buffer" in opt.state[hidden.weight]
    torch.testing.assert_close(
        hidden.weight, before * (1 - 1e-5 * 0.01), rtol=0, atol=0
    )
