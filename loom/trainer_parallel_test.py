"""Compare per-adapter updates on two ranks to serial AdamW."""

from __future__ import annotations

import atexit
import faulthandler
import os
import socket
import time
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

import loom.engine
import loom.train
from loom import LoRAConfig, Parallelism
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch, train_step
from loom.kernels.attention._testing import reference_attention
from loom.parallelism import expert_shards
from loom.train import Trainer, TrainingConfig, sft_step


def _pair(**adapters: object) -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(41)
    serial = build_test_gpt_oss(eager=False, **adapters)
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
    return serial, deepcopy(serial)


def _compare(rank: int, mesh: Parallelism) -> None:
    serial, model = _pair(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    # A larger epsilon keeps Adam from amplifying small reduction differences.
    adam = torch.optim.AdamW(serial.parameters(), eps=1e-4)
    config = TrainingConfig(parallelism=mesh, ep_backend="torch", head_chunk_size=3)
    replica = rank // mesh.cp
    a = [torch.arange(5 + i)[None] + 30 * i for i in range(mesh.dp)]
    b = torch.arange(7)[None] + 80
    more = [row.flip(1) + 100 for row in a]

    with Trainer(model, config, lr=0.001) as trainer:
        for group in trainer.optimizer.param_groups:
            group["eps"] = 1e-4

        def step(slot: int, rows: list[Tensor], lr: float) -> None:
            adam.zero_grad(set_to_none=True)
            adam.param_groups[0]["lr"] = lr
            targets = sum(row.numel() - 1 for row in rows)
            for row in rows:
                logits = serial(row, adapter_slots=torch.full_like(row, slot))
                loss = F.cross_entropy(logits[0, :-1], row[0, 1:], reduction="sum")
                (loss / targets).backward()
            norm = torch.nn.utils.clip_grad_norm_(serial.parameters(), 0.05)
            adam.step()
            actual = trainer.optim_step(slot=slot, lr=lr, max_grad_norm=0.05)
            assert actual.grad_norm == pytest.approx(norm.item(), rel=3e-5)

        # Give A existing moments before B steps in the middle of A's accumulation.
        trainer.forward_backward(Microbatch(a[replica]))
        step(0, a, 0.003)
        mixed = Microbatch(
            torch.cat((a[0], b), 1),
            packed=PackedDocuments.from_lengths((5, 7), "cpu"),
            adapter_slots=torch.tensor([0, 1]),
        )

        def loss(scores: Tensor, local: dict) -> Tensor:
            assert scores.shape == local["target_ids"].shape
            if (mask := local["target_mask"]) is not None:
                scores = scores.masked_fill(~mask, 0)
            return -scores.sum()

        # Only replica zero sees B. CP ranks share the same mixed pack.
        trainer.forward_backward(
            mixed if replica == 0 else Microbatch(a[replica]), loss
        )
        if replica and getattr(model, "loom_replicas", False):
            # An adapter this replica did not use waits for its own update.
            assert all(p.grad is None for p in trainer._params[1])
        step(1, [b], 0.005)
        trainer.forward_backward(Microbatch(more[replica]))
        step(0, a + more, 0.002)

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
        trainer.zero_grad()
        assert sft_step(trainer, [Microbatch(a[replica])]).target_tokens == sum(
            row.numel() - 1 for row in a
        )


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

    forward = nn.Module.__call__ if custom else None
    config = TrainingConfig(parallelism=mesh, ep_backend="torch")
    with Trainer[Tensor](model, config, lr=2e-3, forward_fn=forward) as trainer:
        for group in trainer.optimizer.param_groups:
            group["eps"] = 1e-4
        for _ in range(2):
            for row in rows[rank]:
                if custom:
                    trainer.forward_backward(row, loss)
                else:
                    trainer.forward_backward(Microbatch(row))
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


def _uneven(rank: int) -> None:
    """Replicas start from rank zero and need not make the same calls."""
    serial, model = _pair(lora_rank=4)
    if rank:
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1)
    adam = torch.optim.AdamW(serial.parameters(), lr=2e-3, eps=1e-4)
    rows = [torch.arange(5 + i)[None] + 11 * i for i in range(3)]
    mine = rows[2:] if rank else rows[:2]
    targets = sum(row.numel() - 1 for row in rows)

    def loss(logits: Tensor, row: Tensor) -> Tensor:
        total = F.cross_entropy(logits[0, :-1], row[0, 1:], reduction="sum")
        return total * 2 / targets

    def agree() -> None:
        for name, p in model.named_parameters():
            ref = serial.get_parameter(name)
            torch.testing.assert_close(p, ref, atol=2e-6, rtol=3e-5, msg=name)

    def fail(module: nn.Module, args: object, output: object) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        assert isinstance(hidden, Tensor)
        hidden.register_hook(lambda grad: 1 / 0)

    config = TrainingConfig(parallelism=Parallelism(num_gpus=2))
    with Trainer[Tensor](
        model, config, lr=2e-3, forward_fn=nn.Module.__call__
    ) as trainer:
        for group in trainer.optimizer.param_groups:
            group["eps"] = 1e-4
        for name, p in model.named_parameters():
            assert torch.equal(p, serial.get_parameter(name)), name

        if rank:
            # Later layers already hold gradients when the first one fails.
            layers = getattr(model, "decoder_layers")()
            first = next(iter(layers)).register_forward_hook(fail)
            with pytest.raises(ZeroDivisionError):
                trainer.forward_backward(mine[0], loss)
            first.remove()
            grads = [
                p.grad is None for p in trainer.optimizer.param_groups[0]["params"]
            ]
            assert any(grads) and not all(grads)
            trainer.zero_grad()
        for row in mine:
            trainer.forward_backward(row, loss)
        trainer.optim_step()
        for row in rows:
            (loss(serial(row), row) / 2).backward()
        adam.step()
        adam.zero_grad(set_to_none=True)
        agree()

        # A replica without work contributes a zero gradient.
        if rank == 0:
            trainer.forward_backward(rows[0], loss)
        trainer.optim_step()
        (loss(serial(rows[0]), rows[0]) / 2).backward()
        adam.step()
        agree()


def _context(rank: int) -> None:
    """One CP group shares the token cap and returns scores in document order."""
    _, model = _pair(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2),
        head_chunk_size=3,
        microbatch_tokens=20,
    )
    ids = torch.arange(24)[None] + 5
    lengths, slots = (4, 8, 6), [1, 1, 0]  # Grouping is not its own inverse.
    with Trainer(model, config) as trainer:
        # The last document is padded to 8 tokens for the zigzag split.
        scores = trainer.forward(
            Microbatch(
                ids[:, :18],
                packed=PackedDocuments.from_lengths(lengths, "cpu"),
                adapter_slots=torch.tensor(slots),
            )
        )
        assert scores.shape == (1, 10)
        start = column = 0
        for n, slot in zip(lengths, slots, strict=True):
            one = Microbatch(
                ids[:, start : start + n], adapter_slots=torch.tensor([slot])
            )
            expected = trainer.forward(one)
            width = expected.size(1)
            valid = prepare_microbatch(one, trainer.context_group)["target_mask"]
            piece = scores[:, column : column + width]
            torch.testing.assert_close(
                piece[valid], expected[valid], atol=2e-6, rtol=1e-5
            )
            start, column = start + n, column + width

        trainer.forward_backward(Microbatch(ids[:, :20]))
        for over in (
            Microbatch(ids[:, :21]),
            Microbatch(ids, packed=PackedDocuments.from_lengths((4, 8, 6, 6), "cpu")),
        ):
            with pytest.raises(ValueError, match="microbatch_tokens=20 per CP group"):
                trainer.forward_backward(over)


def _rejections(rank: int) -> None:
    """A request that is bad on one replica is refused on both."""
    row = torch.arange(9)[None] + 40
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2), ep_backend="torch", microbatch_tokens=12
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
    _, model = _pair(lora_rank=4)
    stray = Microbatch(row, adapter_slots=torch.tensor([1]))
    with Trainer(model, config) as trainer:
        with pytest.raises(ValueError, match="invalid or unloaded"):
            trainer.forward(stray if rank == 0 else Microbatch(row))
        refuse(trainer, {"invalid or unloaded": stray})


def _unrelated(rank: int) -> None:
    """A model that was never set up for the world trains alone inside it."""
    serial, model = _pair(lora_adapters=[LoRAConfig(2), LoRAConfig(2)])
    ids = torch.arange(6)[None] + 40 * rank
    batch = [Microbatch(ids, adapter_slots=torch.tensor([rank]))]

    def step(module: nn.Module) -> float:
        params = [p for p in module.parameters() if p.requires_grad]
        # Decay would also move an adapter that only the other job trained.
        optimizer = torch.optim.SGD(params, lr=0.1, weight_decay=0.5)
        return train_step(module, optimizer, batch).grad_norm

    assert step(model) == pytest.approx(step(serial), rel=1e-6)
    for name, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p, serial.get_parameter(name), msg=name)


@reference_attention()
def _worker(rank: int, root: Path, scenario: Callable[[int], None]) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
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
    [_interleaved, _replicas, _uneven, _context, _rejections, _unrelated],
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
