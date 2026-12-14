from __future__ import annotations

import math
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

import loom.train
from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.train import batch_flop_count, sft_step, warmup

A = torch.arange(9)[None] + 40
B = torch.arange(5)[None] + 120
# A larger epsilon keeps Adam from amplifying summation-order differences.
EPS = 1e-4


def _mixed() -> Microbatch:
    return Microbatch(
        torch.cat((A, B), 1),
        packed=PackedDocuments.from_lengths((9, 5), "cpu"),
        adapter_slots=torch.tensor([0, 1]),
    )


def _pair() -> tuple[nn.Module, torch.optim.AdamW, nn.Module]:
    """A serial model with its AdamW and an identical copy for the trainer."""
    torch.manual_seed(41)
    serial = build_test_gpt_oss(
        eager=False, lora_adapters=[LoRAConfig(4), LoRAConfig(3)]
    )
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
    adam = torch.optim.AdamW(serial.parameters(), lr=1e-3, eps=EPS)
    return serial, adam, deepcopy(serial)


def _relax(trainer: Trainer) -> None:
    for group in trainer.optimizer.param_groups:
        group["eps"] = EPS


def _serial_step(
    serial: nn.Module,
    adam: torch.optim.AdamW,
    documents: dict[int, Tensor],
    lr: float = 1e-3,
    clip: float = math.inf,
) -> list[float]:
    """Update each adapter from its own mean loss and its own clipped norm."""
    adam.zero_grad(set_to_none=True)
    adam.param_groups[0]["lr"] = lr
    norms, seen = [], set()
    for slot, row in documents.items():
        logits = serial(row, adapter_slots=torch.full_like(row, slot))
        F.cross_entropy(logits[0, :-1], row[0, 1:]).backward()
        leaves = [
            p for p in serial.parameters() if p.grad is not None and p not in seen
        ]
        seen.update(leaves)
        norms.append(torch.nn.utils.clip_grad_norm_(leaves, clip).item())
    adam.step()
    return norms


def _assert_same(model: nn.Module, serial: nn.Module) -> None:
    for name, p in model.named_parameters():
        if p.requires_grad:
            ref = serial.get_parameter(name)
            torch.testing.assert_close(p, ref, atol=1e-6, rtol=1e-5, msg=name)


@reference_attention()
def test_joint_step_treats_each_adapter_independently() -> None:
    serial, adam, model = _pair()
    with Trainer(model) as trainer:
        _relax(trainer)
        trainer.forward_backward(_mixed())
        # Only the second adapter exceeds the threshold.
        metrics = trainer.optim_step(lr=2e-3, max_grad_norm=0.4)
        first, second = _serial_step(serial, adam, {0: A, 1: B}, 2e-3, 0.4)
        assert first < 0.4 < second
        assert metrics.grad_norm == pytest.approx(math.hypot(first, second), rel=1e-5)
        _assert_same(model, serial)

        # A supplied rate lasts for one update.
        trainer.forward_backward(_mixed())
        trainer.optim_step(slot=0, lr=5e-3)
        assert [g["lr"] for g in trainer.optimizer.param_groups] == [1e-3]
        trainer.optim_step(slot=1)
        _serial_step(serial, adam, {0: A}, 5e-3)
        _serial_step(serial, adam, {1: B})
        _assert_same(model, serial)


@reference_attention()
def test_adamw_settings_last_for_one_adapters_update() -> None:
    serial, adam, model = _pair()
    own = [((0.5, 0.9), 1e-3, 0.3), ((0.8, 0.95), EPS, 0.0)]
    with Trainer(model) as trainer:
        _relax(trainer)
        # The second round continues each adapter's own moments.
        for _ in range(2):
            trainer.forward_backward(_mixed())
            for slot, row in ((0, A), (1, B)):
                betas, eps, decay = own[slot]
                trainer.optim_step(slot=slot, betas=betas, eps=eps, weight_decay=decay)
                adam.param_groups[0].update(betas=betas, eps=eps, weight_decay=decay)
                _serial_step(serial, adam, {slot: row})
        _assert_same(model, serial)
        (group,) = trainer.optimizer.param_groups
        assert (group["betas"], group["eps"]) == ((0.9, 0.999), EPS)
        assert group["weight_decay"] == 0.01

        trainer.forward_backward(_mixed())
        for betas in ((0.9, 1.0), (0.9,)):
            with pytest.raises(ValueError, match="betas"):
                trainer.optim_step(betas=betas)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="positive"):
            trainer.optim_step(eps=0.0)
        with pytest.raises(ValueError, match="nonnegative"):
            trainer.optim_step(weight_decay=-1.0)
        assert trainer.optim_step().grad_norm > 0


@reference_attention()
@pytest.mark.parametrize("slot", [None, 1])
def test_discarded_targets_leave_the_next_mean(slot: int | None) -> None:
    serial, adam, model = _pair()
    row = A[:, :6]
    with Trainer(model) as trainer:
        _relax(trainer)
        trainer.forward_backward(_mixed())
        trainer.zero_grad(slot=slot)
        trainer.forward_backward(Microbatch(row, adapter_slots=torch.tensor([1])))
        (norm,) = _serial_step(serial, adam, {1: row})
        assert trainer.optim_step(slot=1).grad_norm == pytest.approx(norm, rel=1e-5)
        _assert_same(model, serial)


@reference_attention()
def test_failed_updates_discard_their_own_gradients() -> None:
    serial, adam, model = _pair()

    def fail(*_: object) -> None:
        raise RuntimeError("no memory for moments")

    with Trainer(model) as trainer:
        _relax(trainer)
        trainer.forward_backward(_mixed())
        hook = trainer.optimizer.register_step_pre_hook(fail)
        with pytest.raises(RuntimeError, match="moments"):
            trainer.optim_step(slot=1, lr=0.02, max_grad_norm=0.05)
        hook.remove()
        # The failed adapter was already normalized and clipped in place.
        # It starts over. Its neighbor is still pending.
        assert [g["lr"] for g in trainer.optimizer.param_groups] == [1e-3]
        trainer.forward_backward(Microbatch(B, adapter_slots=torch.tensor([1])))
        (norm,) = _serial_step(serial, adam, {1: B})
        assert trainer.optim_step(slot=1).grad_norm == pytest.approx(norm, rel=1e-5)
        (norm,) = _serial_step(serial, adam, {0: A})
        assert trainer.optim_step(slot=0).grad_norm == pytest.approx(norm, rel=1e-5)
        _assert_same(model, serial)

        # So does an adapter that was normalized before a later one failed.
        reduce, calls = loom.train._reduce_and_clip, []

        def fail_second(*args: Any, **kwargs: Any) -> Tensor | None:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("collective failed")
            return reduce(*args, **kwargs)

        trainer.forward_backward(_mixed())
        with (
            patch.object(loom.train, "_reduce_and_clip", fail_second),
            pytest.raises(RuntimeError, match="collective failed"),
        ):
            trainer.optim_step(max_grad_norm=0.05)
        assert all(p.grad is None for p in model.parameters())
        trainer.forward_backward(_mixed())
        trainer.optim_step()
        _serial_step(serial, adam, {0: A, 1: B})
        _assert_same(model, serial)

        with pytest.raises(IndexError):
            sft_step(trainer, [Microbatch(A), Microbatch(torch.full((1, 4), 9999))])
        assert sft_step(trainer, [Microbatch(A)]).target_tokens == 8


@reference_attention()
def test_warmup_changes_nothing_and_requires_an_idle_trainer() -> None:
    _, _, model = _pair()
    with Trainer(model) as trainer:
        trainer.forward_backward(_mixed())
        trainer.optim_step(slot=0)  # Only the first adapter has moments.
        trainer.zero_grad()
        weights = deepcopy(model.state_dict())
        moments = deepcopy(trainer.optimizer.state_dict())
        rng = torch.get_rng_state()
        warmup(trainer, [_mixed()])
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(p.grad is None for p in model.parameters())
        torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
        torch.testing.assert_close(
            trainer.optimizer.state_dict(), moments, rtol=0, atol=0
        )

        trainer.forward_backward(_mixed())
        for step in (warmup, sft_step):
            with pytest.raises(RuntimeError, match="accumulated gradients"):
                step(trainer, [_mixed()])


@reference_attention()
@pytest.mark.parametrize("chunk", [0, 3])
def test_scores_keep_document_order(chunk: int) -> None:
    _, _, model = _pair()
    ids = torch.arange(15)[None] + 5
    lengths, slots = (4, 6, 5), [1, 1, 0]  # Grouping is not its own inverse.
    packed = Microbatch(
        ids,
        packed=PackedDocuments.from_lengths(lengths, "cpu"),
        adapter_slots=torch.tensor(slots),
    )
    rows = torch.stack([torch.arange(6) + 7 * i for i in range(3)])
    with Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer:

        def score(row: Tensor, slot: int) -> Tensor:
            return trainer.forward(Microbatch(row, adapter_slots=torch.tensor([slot])))

        scores = trainer.forward(packed)
        start = 0
        for n, slot in zip(lengths, slots, strict=True):
            one = score(ids[:, start : start + n], slot)
            torch.testing.assert_close(scores[:, start : start + one.size(1)], one)
            start += n
        scores = trainer.forward(Microbatch(rows, adapter_slots=torch.tensor(slots)))
        for i, slot in enumerate(slots):
            torch.testing.assert_close(scores[i : i + 1], score(rows[i : i + 1], slot))


@reference_attention()
def test_packed_scoring_and_selective_discard() -> None:
    model = build_test_gpt_oss(eager=False, max_lora_rank=4, num_adapters=2)
    ids = torch.arange(8)[None]
    batch = Microbatch(
        ids,
        packed=PackedDocuments.from_lengths((3, 5), "cpu"),
        adapter_slots=torch.tensor([1, 0]),
    )
    with Trainer(
        model, TrainingConfig(head_chunk_size=3, microbatch_tokens=8)
    ) as trainer:
        trainer.add_adapter(slot=0, config=LoRAConfig(4))
        trainer.add_adapter(slot=1, config=LoRAConfig(3))
        with pytest.raises(ValueError, match="microbatch_tokens"):
            trainer.forward_backward(Microbatch(torch.arange(9)[None]))
        trainer.forward_backward(batch)
        a = model.get_parameter("lm_head.lora_B.weight")
        b = model.get_parameter("lm_head.extra_adapters.0.lora_B.weight")
        assert a.grad is not None and b.grad is not None
        grad = a.grad.clone()
        scores = trainer.forward(batch)
        assert not scores.requires_grad
        first = Microbatch(ids[:, :3], adapter_slots=torch.tensor([1]))
        torch.testing.assert_close(scores[:, :2], trainer.forward(first))
        torch.testing.assert_close(
            scores[:, 3:], trainer.forward(Microbatch(ids[:, 3:]))
        )
        trainer.zero_grad(slot=1)
        assert b.grad is None and torch.equal(a.grad, grad)
        trainer.optim_step(slot=[0, 1])
        assert a in trainer.optimizer.state and b not in trainer.optimizer.state
        assert a.grad is None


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
        before = model(ids).detach()
        key = next(iter(weights))
        save_file({**weights, key: weights[key][:1]}, file)
        with pytest.raises(ValueError, match="tensor"):
            training.load_adapter(tmp_path / "head")
        assert state[current]["step"].item() == 1
        torch.testing.assert_close(model(ids), before, rtol=0, atol=0)


def test_saved_optimizer_state_continues_an_adapter(tmp_path: Path) -> None:
    torch.manual_seed(41)
    model = build_test_gpt_oss(max_lora_rank=7, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    first, second = [Microbatch(ids)], [Microbatch(ids.flip(0) + 7)]
    with Trainer(model, lr=0.01) as trainer:
        trainer.add_adapter(LoRAConfig(5), seed=1)
        state = trainer.optimizer.state
        trainer.save_adapter(tmp_path / "new", optimizer_state=True)
        sft_step(trainer, first)
        sft_step(trainer, second)
        trainer.save_adapter(tmp_path / "resumable", optimizer_state=True)
        trainer.save_adapter(tmp_path / "weights")
        assert not (tmp_path / "weights" / "loom_optimizer.safetensors").exists()
        moments = load_file(tmp_path / "resumable" / "loom_optimizer.safetensors")
        # Files hold the logical rank, not the reserved capacity.
        ranks = {v.shape[-2] for k, v in moments.items() if ".lora_A.weight.exp" in k}
        assert ranks == {5}
        sft_step(trainer, first)
        leaves = list(state)
        expected = [p.detach().clone() for p in leaves]
        history = [{k: v.clone() for k, v in state[p].items()} for p in leaves]

        trainer.load_adapter(tmp_path / "resumable", optimizer_state=True)
        assert state.keys() == set(leaves)
        assert {int(entry["step"]) for entry in state.values()} == {2}
        sft_step(trainer, first)
        for p, weight, entry in zip(leaves, expected, history, strict=True):
            assert torch.equal(p, weight)
            assert all(torch.equal(state[p][k], v) for k, v in entry.items())

        # The same snapshot continues in another index.
        trainer.load_adapter(tmp_path / "resumable", slot=1, optimizer_state=True)
        sft_step(trainer, [Microbatch(ids, adapter_slots=torch.tensor([1, 1]))])
        other = torch.ones_like(ids)
        torch.testing.assert_close(model(ids, adapter_slots=other), model(ids))
        trainer.remove_adapter(slot=1)

        # Without its history AdamW takes a different third step.
        trainer.load_adapter(tmp_path / "weights")
        assert not state
        sft_step(trainer, first)
        assert not all(torch.equal(p, w) for p, w in zip(leaves, expected, strict=True))

        before = model(ids).detach()
        with pytest.raises(ValueError, match="without optimizer state"):
            trainer.load_adapter(tmp_path / "weights", optimizer_state=True)
        file = tmp_path / "resumable" / "loom_optimizer.safetensors"
        key = next(k for k in moments if k.endswith(".exp_avg"))
        save_file({**moments, key: moments[key][:1]}, file)
        with pytest.raises(ValueError, match="tensor"):
            trainer.load_adapter(tmp_path / "resumable", optimizer_state=True)
        del moments[key]
        save_file(moments, file)
        with pytest.raises(ValueError, match="keys differ"):
            trainer.load_adapter(tmp_path / "resumable", optimizer_state=True)
        assert {int(entry["step"]) for entry in state.values()} == {1}
        torch.testing.assert_close(model(ids), before, rtol=0, atol=0)

        # An adapter saved before its first update loads without any history.
        trainer.load_adapter(tmp_path / "new", optimizer_state=True)
        assert not state


def _resume_distributed(rank: int, root: Path) -> None:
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
        batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]) + rank)]
        with Trainer(model, config, lr=0.01) as training:
            training.add_adapter(LoRAConfig(3), seed=42)
            state = training.optimizer.state
            sft_step(training, batch)
            sft_step(training, batch)
            training.save_adapter(root / "resumable", optimizer_state=True)
            sft_step(training, batch)
            leaves = list(state)
            expected = [p.detach().clone() for p in leaves]
            history = [{k: v.clone() for k, v in state[p].items()} for p in leaves]
            training.load_adapter(root / "resumable", optimizer_state=True)
            assert {int(entry["step"]) for entry in state.values()} == {2}
            sft_step(training, batch)
            for p, weight, entry in zip(leaves, expected, history, strict=True):
                assert torch.equal(p, weight)
                assert all(torch.equal(state[p][k], v) for k, v in entry.items())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_optimizer_state_resumes_distributed_experts(tmp_path: Path) -> None:
    run_cpu_workers(_resume_distributed, tmp_path)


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
            training.save_adapter(root / "stepped", slot=1)
            training.load_adapter(root / "stepped")
            torch.testing.assert_close(
                model(ids), model(ids, adapter_slots=routed), atol=0, rtol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_swap_distributed_experts(tmp_path: Path) -> None:
    run_cpu_workers(_swap_distributed, tmp_path)
