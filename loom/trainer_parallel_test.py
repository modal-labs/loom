"""Compare per-adapter updates on two ranks to serial AdamW."""

from __future__ import annotations

import atexit
import faulthandler
import math
import os
import socket
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

import loom.engine
import loom.train
from loom import LoRAConfig, LossChunk, LossReduction, Parallelism
from loom._sft import sft_step
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers, train_step
from loom.engine import Microbatch, PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.parallelism import expert_shards
from loom.train import Trainer, TrainingConfig


def _pair(**adapters: object) -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(41)
    serial = build_test_gpt_oss(**adapters)
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
    return serial, deepcopy(serial)


def _custom_ce(chunk: LossChunk) -> Tensor:
    assert chunk.logprobs.shape == chunk.target_ids.shape
    return -chunk.logprobs.masked_fill(~chunk.mask, 0).sum()


def _compare(rank: int, mesh: Parallelism) -> None:
    serial, model = _pair(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    if rank and mesh.ep == mesh.fsdp == 1:
        # Replicas start from rank zero's weights.
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1)
    adam = torch.optim.AdamW(serial.parameters())
    config = TrainingConfig(parallelism=mesh, head_chunk_size=3)
    replica = rank // mesh.cp
    a = [torch.arange(5 + i)[None] + 30 * i for i in range(mesh.dp)]
    b = torch.arange(7)[None] + 80
    more = [row.flip(1) + 100 for row in a]

    def count(rows: list[Tensor]) -> int:
        return sum(row.numel() - 1 for row in rows)

    with Trainer(model, config, lr=0.001) as trainer:

        def serial_step(
            slot: int, rows: list[Tensor], lr: float, **adamw: Any
        ) -> float:
            # A larger epsilon keeps Adam from amplifying reduction differences.
            settings: dict[str, Any] = {"betas": (0.9, 0.999), "weight_decay": 0.01}
            settings.update(adamw, lr=lr, eps=1e-4)
            adam.zero_grad(set_to_none=True)
            adam.param_groups[0].update(settings)
            for row in rows:
                logits = serial(row, adapter_slots=torch.full_like(row, slot))
                loss = F.cross_entropy(logits[0, :-1], row[0, 1:], reduction="sum")
                (loss / count(rows)).backward()
            norm = torch.nn.utils.clip_grad_norm_(serial.parameters(), 0.05)
            adam.step()
            return norm.item()

        def step(slot: int, rows: list[Tensor], lr: float, **adamw: Any) -> None:
            expected = serial_step(slot, rows, lr, **adamw)
            actual = trainer.optim_step(
                slot=slot, max_grad_norm=0.05, lr=lr, eps=1e-4, **adamw
            )
            assert actual.target_tokens == count(rows)
            assert actual.grad_norm == pytest.approx(expected, rel=3e-5)

        # Give A existing moments before B steps in the middle of A's accumulation.
        trainer.forward_backward(Microbatch(a[replica]))
        step(0, a, 0.003)
        mixed = Microbatch(
            torch.cat((a[0], b), 1),
            packed=PackedDocuments.from_lengths((5, 7), "cpu"),
            adapter_slots=torch.tensor([0, 1]),
        )

        # Only replica zero sees B. CP ranks share the same mixed pack.
        trainer.forward_backward(
            mixed if replica == 0 else Microbatch(a[replica]), chunk_loss_fn=_custom_ce
        )
        if replica and getattr(model, "loom_replicas", False):
            # An adapter this replica did not use waits for its own update.
            assert all(p.grad is None for p in trainer._params[1])
        # Supplied AdamW settings last for one adapter's update.
        step(1, [b], 0.005, betas=(0.5, 0.9), weight_decay=0.3)
        trainer.forward_backward(Microbatch(more[replica]))
        step(0, a + more, 0.002)
        (group, *_) = trainer.optimizer.param_groups
        assert (group["lr"], group["betas"], group["eps"]) == (
            0.001,
            (0.9, 0.999),
            1e-8,
        )

        # The combined reduction must normalize and clip A and B independently,
        # including when only replica zero contributed to B.
        trainer.forward_backward(mixed if replica == 0 else Microbatch(a[replica]))
        expected_norm = math.hypot(serial_step(0, a, 0.002), serial_step(1, [b], 0.002))
        both = trainer.optim_step(lr=0.002, eps=1e-4, max_grad_norm=0.05)
        assert both.grad_norm == pytest.approx(expected_norm, rel=3e-5)

        sharded = expert_shards(model) if mesh.ep > 1 else set()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            ref = serial.get_parameter(name)

            def local(t: Tensor) -> Tensor:
                return (
                    t.chunk(mesh.ep)[rank % mesh.ep] if p in sharded and t.ndim else t
                )

            assert p.grad is None
            torch.testing.assert_close(p, local(ref), atol=2e-6, rtol=3e-5, msg=name)
            expected = {key: local(value) for key, value in adam.state[ref].items()}
            torch.testing.assert_close(
                trainer.optimizer.state[p], expected, atol=5e-8, rtol=6e-5, msg=name
            )

        # B is pending on replica zero alone. Every rank must refuse to
        # overwrite it with a standalone step.
        trainer.forward_backward(mixed if replica == 0 else Microbatch(a[replica]))
        trainer.zero_grad(slot=0)
        with pytest.raises(RuntimeError, match="accumulated gradients"):
            sft_step(trainer, [Microbatch(a[replica])])
        # Discarded gradients take their target counts with them.
        trainer.zero_grad()
        for slot in range(2):
            slots = torch.tensor([slot])
            trainer.forward_backward(Microbatch(more[replica], adapter_slots=slots))
            step(slot, more, 0.002)

        if mesh.ep == mesh.fsdp == 1:
            invalid = Microbatch(torch.tensor([[0, -1 if rank == 0 else 1]]))
            with pytest.raises(ValueError):
                sft_step(trainer, [invalid])
            assert all(p.grad is None for p in model.parameters())

        # Replicas may bring different numbers of microbatches to one step.
        rows = [[a[i], more[i]][: 2 - i] for i in range(mesh.dp)]
        result = sft_step(trainer, [Microbatch(row) for row in rows[replica]])
        assert result.target_tokens == sum(count(part) for part in rows)

        # Grouping by adapter is not its own inverse here.
        ids, lengths, slots = torch.arange(15)[None] + 5, (4, 6, 5), [1, 1, 0]
        packed = PackedDocuments.from_lengths(lengths, "cpu")
        scores = trainer.forward(
            Microbatch(ids, packed=packed, adapter_slots=torch.tensor(slots))
        ).logprobs
        for n, slot, start in zip(lengths, slots, (0, 4, 10), strict=True):
            one = Microbatch(
                ids[:, start : start + n], adapter_slots=torch.tensor([slot])
            )
            expected = trainer.forward(one).logprobs
            torch.testing.assert_close(scores[:, start : start + n - 1], expected)


@reference_ep()
def _interleaved(rank: int) -> None:
    _compare(rank, Parallelism(num_gpus=2))
    _compare(rank, Parallelism(num_gpus=2, ep=2))
    _compare(rank, Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2))


def _compare_single(rank: int, mesh: Parallelism, custom: bool) -> None:
    """One adapter on two data replicas, natively or as a host runtime drives it."""
    serial, model = _pair(lora_rank=4)
    adam = torch.optim.AdamW(serial.parameters(), lr=2e-3, eps=1e-4)
    rows = [
        [torch.arange(5 + 2 * r + i)[None] + 30 * r + 7 * i for i in range(2)]
        for r in range(2)
    ]
    targets = sum(row.numel() - 1 for part in rows for row in part)

    def loss(logits: Tensor, row: Tensor) -> Tensor:
        # A custom objective owns its mean, here over both replicas.
        total = F.cross_entropy(logits[0, :-1], row[0, 1:], reduction="sum")
        return total * 2 / targets

    config = TrainingConfig(parallelism=mesh)
    with Trainer(
        model,
        config,
        lr=2e-3,
        loss_reduction=LossReduction.RANK_MEAN if custom else LossReduction.MEAN,
    ) as trainer:
        for group in trainer.optimizer.param_groups:
            group["eps"] = 1e-4
        for _ in range(2):
            for row in rows[rank]:
                trainer.forward_backward(
                    Microbatch(row),
                    chunk_loss_fn=(lambda chunk: _custom_ce(chunk) * 2 / targets)
                    if custom
                    else None,
                )
            with patch.object(
                loom.engine,
                "_synchronize_local_gradients",
                wraps=loom.engine._synchronize_local_gradients,
            ) as manual:
                metrics = trainer.optim_step(max_grad_norm=0.05)
            # Every layout reduces its local leaves at the update.
            assert manual.called and trainer.model is model

            adam.zero_grad(set_to_none=True)
            for row in (row for part in rows for row in part):
                (loss(serial(row), row) / 2).backward()
            norm = torch.nn.utils.clip_grad_norm_(serial.parameters(), 0.05).item()
            adam.step()
            assert norm > 0.05
            assert metrics.grad_norm == pytest.approx(norm, rel=3e-5)
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is None
                value = p.full_tensor() if isinstance(p, DTensor) else p
                ref = serial.get_parameter(name)
                torch.testing.assert_close(value, ref, atol=2e-6, rtol=3e-5, msg=name)


def _replicas(rank: int) -> None:
    _compare_single(rank, Parallelism(num_gpus=2), custom=False)
    _compare_single(rank, Parallelism(num_gpus=2), custom=True)
    _compare_single(rank, Parallelism(num_gpus=2, fsdp=2), custom=False)


@reference_ep()
def _rejections(rank: int) -> None:
    """Reject bad inputs everywhere before FSDP or EP collectives."""
    row = torch.arange(9)[None] + 40
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, fsdp=2), microbatch_tokens=12
    )

    def refuse(trainer: Trainer, bad: dict[str, Microbatch]) -> None:
        for message, microbatch in bad.items():
            with pytest.raises(ValueError, match=message):
                trainer.forward_backward(microbatch if rank == 0 else Microbatch(row))
            assert all(p.grad is None for p in trainer.model.parameters())
        trainer.forward_backward(Microbatch(row))
        assert trainer.optim_step().grad_norm > 0

    _, model = _pair(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    with Trainer(model, config) as trainer:
        refuse(
            trainer,
            {
                "microbatch_tokens=12": Microbatch(torch.arange(13)[None] + 40),
                "invalid or unloaded": Microbatch(row, adapter_slots=torch.tensor([2])),
            },
        )

    # A single adapter skips grouping.
    config = TrainingConfig(parallelism=Parallelism(num_gpus=2, ep=2))
    _, model = _pair(lora_rank=4)
    stray = Microbatch(row, adapter_slots=torch.tensor([1]))
    with Trainer(model, config) as trainer:
        with pytest.raises(ValueError, match="invalid or unloaded"):
            trainer.forward(stray if rank == 0 else Microbatch(row))
        refuse(trainer, {"invalid or unloaded": stray})
        wrapped = DistributedDataParallel(model)
        with pytest.raises(TypeError, match="not a DistributedDataParallel"):
            train_step(wrapped, trainer.optimizer, [Microbatch(row)])
        assert {int(s["step"]) for s in trainer.optimizer.state.values()} == {1}


def _uneven(rank: int) -> None:
    world = dist.get_world_size()
    layout = Parallelism(num_gpus=world, cp=world // 2)
    replica = rank // layout.cp
    serial, model = _pair(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    adam = torch.optim.AdamW(serial.parameters(), eps=1e-4)
    config = TrainingConfig(
        parallelism=layout, head_chunk_size=3, microbatch_tokens=None
    )

    with Trainer(model, config, loss_reduction=LossReduction.SUM) as trainer:
        # Only one CP group enters validation. Its first rank has a bad ID.
        if replica == 0:
            bad = Microbatch(torch.tensor([[0, -1 if rank == 0 else 1]]))
            with pytest.raises(ValueError, match="outside model vocabulary"):
                trainer.forward(bad)

        # Unequal work, one entirely idle replica, then no work anywhere.
        rows = [torch.arange(5 + i)[None] + 20 * i for i in range(4)]
        for steps in (([0, 1], [2]), ([], [3]), ([], [])):
            for i in steps[replica]:
                batch = Microbatch(
                    rows[i], adapter_slots=torch.tensor([i % 2]), sr_seed=i
                )
                assert trainer.forward(batch).logprobs.isfinite().all()
                trainer.forward_backward(batch, chunk_loss_fn=_custom_ce)

            adam.zero_grad(set_to_none=True)
            for i in steps[0] + steps[1]:
                row = rows[i]
                logits = serial(row, adapter_slots=torch.full_like(row, i % 2))
                F.cross_entropy(logits[0, :-1], row[0, 1:], reduction="sum").backward()
            norm = nn.utils.clip_grad_norm_(serial.parameters(), float("inf"))
            adam.step()
            metrics = trainer.optim_step(eps=1e-4)
            expected = tuple(sorted({i % 2 for i in steps[0] + steps[1]}))
            assert metrics.updated_slots == expected
            assert metrics.skipped_slots == ()
            assert metrics.grad_norm == pytest.approx(norm.item(), rel=3e-5)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    ref = serial.get_parameter(name)
                    torch.testing.assert_close(p, ref, atol=2e-6, rtol=3e-5)
                    torch.testing.assert_close(
                        trainer.optimizer.state[p],
                        adam.state[ref],
                        atol=5e-8,
                        rtol=6e-5,
                    )

    if layout.cp == 1:
        with Trainer(build_test_gpt_oss(), config) as trainer:
            if rank == 0:
                trainer.forward_backward(Microbatch(rows[0]))
            assert trainer.optim_step().grad_norm > 0
    else:
        _uneven_zero_replay(rank)


def _uneven_zero_replay(rank: int) -> None:
    from loom.optimizer.sharding import local

    # Rank zero must round its shard of the three active replicas' gradients
    # even though it has no new microbatch seed.
    row = torch.arange(7)[None] + 20 * rank

    def replay(
        config: TrainingConfig, discarded_seed: int | None
    ) -> tuple[float, dict, list]:
        torch.manual_seed(41)
        model = build_test_gpt_oss(dtype=torch.bfloat16)
        with Trainer(model, config) as trainer:
            if discarded_seed is not None:
                trainer.forward_backward(Microbatch(row, sr_seed=discarded_seed))
                trainer.zero_grad()
            if rank != 0:
                trainer.forward_backward(Microbatch(row, sr_seed=37 + rank))
            elif discarded_seed is None:
                # The reference contributes zero using rank one's seed.
                mask = torch.zeros_like(row, dtype=torch.bool)
                trainer.forward_backward(Microbatch(row, mask, sr_seed=38))
                assert any(p.grad is not None for p in model.parameters())
            # beta1=0 stores the normalized gradient in the first moment.
            norm = trainer.optim_step(betas=(0.0, 0.999)).grad_norm
            assert norm > 0
            state = [
                {k: local(v) for k, v in entry.items()}
                for entry in trainer.optimizer.state.values()
            ]
            return norm, model.state_dict(), state

    for transport in (None, "bf16_a2a"):
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=4), fsdp_reduce_scatter=transport
        )
        expected = replay(config, None)
        for seed in (11, 29):
            torch.testing.assert_close(replay(config, seed), expected, atol=0, rtol=0)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_uneven_dp_matches_serial(tmp_path: Path, world: int) -> None:
    run_cpu_workers(_worker, tmp_path, _uneven, world, nprocs=world)


@reference_attention()
def _worker(
    rank: int, root: Path, scenario: Callable[[int], None], world_size: int = 2
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        scenario(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize(
    "scenario",
    [_interleaved, _replicas, _rejections],
)
def test_two_ranks_match_serial_training(
    tmp_path: Path, scenario: Callable[[int], None]
) -> None:
    run_cpu_workers(_worker, tmp_path, scenario)


@reference_attention()
def _own_group(rank: int, port: int) -> None:
    os.environ.update(
        RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)
    )
    # A second rendezvous in this process would block.
    faulthandler.dump_traceback_later(120, exit=True)
    config = TrainingConfig(parallelism=Parallelism(num_gpus=2))
    hook = loom.train._destroy_process_group
    with (
        patch.object(atexit, "register", wraps=atexit.register) as register,
        patch.object(atexit, "unregister", wraps=atexit.unregister) as unregister,
    ):
        for _ in range(2):
            _, model = _pair(lora_rank=4)
            with Trainer(model, config) as trainer:
                trainer.forward_backward(Microbatch(torch.arange(6)[None] + rank))
                assert trainer.optim_step().grad_norm > 0
            assert dist.get_world_size() == 2
            # Ranks rarely reach the next context together.
            time.sleep(0.5 * rank)
        # The creating context closes the group at exit, unless a worker fails.
        register.assert_called_once_with(hook)
        unregister.assert_not_called()
        with (
            pytest.raises(RuntimeError, match="worker failed"),
            Trainer(_pair(lora_rank=4)[1], config),
        ):
            raise RuntimeError("worker failed")
        unregister.assert_called_once_with(hook)
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_later_trainers_reuse_the_first_process_group() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    run_cpu_workers(_own_group, port)
