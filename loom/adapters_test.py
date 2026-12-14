from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional as F

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.parallelism import expert_shards
from loom.train import batch_flop_count, sft_step


def _compare(rank: int, mesh: Parallelism) -> None:
    torch.manual_seed(41)
    serial = build_test_gpt_oss(
        eager=False, lora_adapters=[LoRAConfig(4), LoRAConfig(3)]
    )
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
        model = deepcopy(serial)
        if rank and mesh.ep == mesh.fsdp == 1:
            # Replicas start from rank zero's weights.
            for p in model.parameters():
                p.add_(1)
    adam = torch.optim.AdamW(serial.parameters())
    config = TrainingConfig(parallelism=mesh, ep_backend="torch", head_chunk_size=3)
    replica = rank // mesh.cp
    a = [torch.arange(5 + i)[None] + 30 * i for i in range(mesh.dp)]
    b = torch.arange(7)[None] + 80
    more = [row.flip(1) + 100 for row in a]

    def count(rows: list[Tensor]) -> int:
        return sum(row.numel() - 1 for row in rows)

    with Trainer(model, config, lr=0.001) as trainer:

        def step(slot: int, rows: list[Tensor], lr: float, **adamw: Any) -> None:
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
            actual = trainer.optim_step(slot=slot, max_grad_norm=0.05, **settings)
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
        for eps, decay in ((0.0, 0.0), (1e-4, -1.0)):
            with pytest.raises(ValueError):
                trainer.optim_step(eps=eps, weight_decay=decay)
        with pytest.raises(ValueError, match="betas"):
            trainer.optim_step(betas=(0.9,))  # ty: ignore[invalid-argument-type]

        # Replicas may bring different numbers of microbatches to one step.
        rows = [[a[i], more[i]][: 2 - i] for i in range(mesh.dp)]
        result = sft_step(trainer, [Microbatch(row) for row in rows[replica]])
        assert result.target_tokens == sum(count(part) for part in rows)

        if mesh.cp == 1:
            # Grouping by adapter is not its own inverse here.
            ids, lengths, slots = torch.arange(15)[None] + 5, (4, 6, 5), [1, 1, 0]
            packed = PackedDocuments.from_lengths(lengths, "cpu")
            scores = trainer.forward(
                Microbatch(ids, packed=packed, adapter_slots=torch.tensor(slots))
            )
            for n, slot, start in zip(lengths, slots, (0, 4, 10), strict=True):
                one = Microbatch(
                    ids[:, start : start + n], adapter_slots=torch.tensor([slot])
                )
                expected = trainer.forward(one)
                torch.testing.assert_close(scores[:, start : start + n - 1], expected)


@reference_attention()
def _interleave(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        _compare(rank, Parallelism(num_gpus=2))
        _compare(rank, Parallelism(num_gpus=2, ep=2))
        _compare(rank, Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_interleaved_adapter_updates_match_serial_adamw(tmp_path: Path) -> None:
    run_cpu_workers(_interleave, tmp_path)


def test_reuse_preserves_other_adapter_and_rejects_bad_snapshot(tmp_path: Path) -> None:
    model = build_test_gpt_oss(max_lora_rank=7, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    leaves = tuple(model.parameters())
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    head = LoRAConfig(3, train_attn=False, train_mlp=False)
    with Trainer(model, lr=0.01) as training:
        with pytest.raises(ValueError, match="unloaded"):
            model(ids)
        with pytest.raises(ValueError, match="max_lora_rank"):
            training.add_adapter(LoRAConfig(8))
        training.add_adapter(LoRAConfig(7))
        training.add_adapter(head, slot=1, seed=1)
        sft_step(training, [Microbatch(ids, adapter_slots=torch.tensor([0, 1]))])
        state = training.optimizer.state
        other = model.get_parameter("lm_head.extra_adapters.0.lora_B.weight")
        assert len(state) > 2
        previous = other.detach().clone()
        moments = state[other]
        training.save_adapter(tmp_path / "head", slot=1)
        file = tmp_path / "head" / "adapter_model.safetensors"
        weights = load_file(file)
        assert {tuple(w.shape) for w in weights.values()} == {(3, 64), (512, 3)}
        training.remove_adapter()
        assert len(state) == 2
        assert all(p.grad is None for p in leaves if p not in state)
        with pytest.raises(ValueError, match="unloaded"):
            batch_flop_count(model, [3])
        training.load_adapter(tmp_path / "head")
        assert model.lora_adapters == (head, head)
        assert torch.equal(other, previous) and state[other] is moments
        assert all(a is b for a, b in zip(model.parameters(), leaves, strict=True))
        torch.testing.assert_close(
            model(ids), model(ids, adapter_slots=torch.ones_like(ids))
        )

        sft_step(training, [Microbatch(ids)])
        current = model.get_parameter("lm_head.lora_B.weight")
        assert state[current]["step"].item() == 1
        # Saved AdamW history continues exactly. Weights alone restart it.
        training.save_adapter(tmp_path / "resume", optimizer_state=True)
        sft_step(training, [Microbatch(ids)])
        expected = current.detach().clone()
        for kept in (True, False):
            training.load_adapter(tmp_path / "resume", optimizer_state=kept)
            assert (current in state) == kept
            sft_step(training, [Microbatch(ids)])
            assert torch.equal(current, expected) == kept
        training.save_adapter(tmp_path / "resume")
        with pytest.raises(ValueError, match="without optimizer state"):
            training.load_adapter(tmp_path / "resume", optimizer_state=True)
        before = model(ids).detach()
        key = next(iter(weights))
        save_file({**weights, key: weights[key][:1]}, file)
        with pytest.raises(ValueError, match="tensor"):
            training.load_adapter(tmp_path / "head")
        assert state[current]["step"].item() == 1
        torch.testing.assert_close(model(ids), before, rtol=0, atol=0)


def _swap_distributed(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(41)
        model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
        model.base_model_name_or_path = "fixtures/base"
        layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
        config = TrainingConfig(parallelism=layout, ep_backend="torch")
        ids = torch.tensor([[1, 2, 3, 4]]) + rank
        with Trainer(model, config, lr=0.01) as training:
            training.add_adapter(LoRAConfig(3), seed=42)
            sft_step(training, [Microbatch(ids)])
            training.save_adapter(root / "original")
            expected = model(ids).detach()
            training.remove_adapter()
            training.load_adapter(root / "original", slot=1)
            assert not training.optimizer.state
            with pytest.raises(ValueError, match="unloaded"):
                sft_step(
                    training, [Microbatch(ids, adapter_slots=torch.tensor([rank]))]
                )
            actual = model(ids, adapter_slots=torch.ones_like(ids))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            routed = torch.ones_like(ids)
            sft_step(training, [Microbatch(ids, adapter_slots=torch.tensor([1]))])
            assert {int(s["step"]) for s in training.optimizer.state.values()} == {1}
            training.save_adapter(root / "stepped", slot=1, optimizer_state=True)
            training.load_adapter(root / "stepped", optimizer_state=True)
            # Both indices continue from the same weights and AdamW history.
            for slot in range(2):
                batch = Microbatch(ids, adapter_slots=torch.tensor([slot]))
                sft_step(training, [batch])
            torch.testing.assert_close(
                model(ids), model(ids, adapter_slots=routed), atol=0, rtol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_swap_distributed_experts(tmp_path: Path) -> None:
    run_cpu_workers(_swap_distributed, tmp_path)
