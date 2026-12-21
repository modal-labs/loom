"""Check that a summed loss gives the same gradient as serial accumulation."""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from loom import (
    LoRAConfig,
    LossReduction,
    Microbatch,
    Parallelism,
    Trainer,
    TrainingConfig,
)
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.kernels.attention._testing import reference_attention


def test_invalid_loss_reduction() -> None:
    with pytest.raises(ValueError, match="LossReduction"):
        Trainer(nn.Linear(2, 2), loss_reduction="none")  # ty: ignore[invalid-argument-type]


def _loss(logits: Tensor, ids: Tensor) -> Tensor:
    return F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="sum")


def _native(rank: int, layout: Parallelism) -> None:
    torch.manual_seed(42)
    model = build_test_gpt_oss(lora_adapters=[LoRAConfig(4), LoRAConfig(2)])
    serial = deepcopy(model)
    rows = [torch.arange(7 + i)[None] + 10 * i for i in range(layout.dp)]
    for ids in rows:
        _loss(serial(ids), ids).backward()
    expected = nn.utils.clip_grad_norm_(serial.parameters(), 0.05).item()
    assert expected > 0.05

    config = TrainingConfig(parallelism=layout)
    with Trainer(model, config, loss_reduction=LossReduction.SUM) as trainer:
        row = rows[rank // layout.cp]
        trainer.forward_backward(Microbatch(row))
        # A fully masked adapter can have materialized zero gradients. It
        # must receive neither Adam moments nor decoupled weight decay.
        trainer.forward_backward(
            Microbatch(
                row,
                loss_mask=torch.zeros_like(row, dtype=torch.bool),
                adapter_slots=torch.tensor([1 if rank // layout.cp == 0 else 0]),
            )
        )
        metrics = trainer.optim_step(max_grad_norm=0.05)
        assert metrics.grad_norm == pytest.approx(expected, rel=3e-5)
        assert metrics.updated_slots == (0,)
        assert all(p not in trainer.optimizer.state for p in trainer._params[1])

        if layout.ep == layout.fsdp == 1:
            # A host can supply its own backward without target counts.
            # Both ranks contribute to slot 0. Only rank zero uses slot 1.
            a, b = (params[0] for params in trainer._params)
            (a.flatten()[0] * (rank + 1)).backward()
            if rank == 0:
                (b.flatten()[0] * 4).backward()
            assert trainer.optim_step(slot=1, max_grad_norm=2).grad_norm == 4
            moment = trainer.optimizer.state[b]["exp_avg"].flatten()[0]
            assert moment.item() == pytest.approx(0.2)
            assert trainer.optim_step().grad_norm == 3
            assert trainer.optim_step().grad_norm == 0


def _callback(rank: int) -> None:
    config = TrainingConfig(parallelism=Parallelism(num_gpus=2))
    rows = [torch.arange(5 + i)[None] + 10 * i for i in range(2)]
    torch.manual_seed(55)
    model = build_test_gpt_oss(lora_rank=4)
    serial = deepcopy(model)
    for row in rows:
        _loss(serial(row), row).backward()
    expected = nn.utils.clip_grad_norm_(serial.parameters(), float("inf")).item()
    with Trainer(model, config, loss_reduction=LossReduction.SUM) as trainer:
        batch = Microbatch(rows[rank])
        trainer.forward_backward(
            batch, loss_fn=lambda logits, _: _loss(logits, rows[rank])
        )
        assert trainer.optim_step().grad_norm == pytest.approx(expected, rel=3e-5)


@reference_attention()
@reference_ep()
def _worker(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        _native(rank, Parallelism(num_gpus=2))
        _native(rank, Parallelism(num_gpus=2, ep=2))
        _native(rank, Parallelism(num_gpus=2, ep=2, cp=2, fsdp=2))
        _callback(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_global_sum(tmp_path: Path) -> None:
    run_cpu_workers(_worker, tmp_path)
