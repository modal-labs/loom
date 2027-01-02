"""One tenant's data, gradients, and failed loads must stay isolated."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch import Tensor

from loom import (
    IGNORE_INDEX,
    LoRAConfig,
    LossChunk,
    LossReduction,
    Microbatch,
    Parallelism,
    Trainer,
    TrainingConfig,
)
from loom._sft import sft_step
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention


def _state(trainer: Trainer, slot: int) -> list[Tensor]:
    return [
        x.detach().clone()
        for p in trainer._params[slot]
        for x in (p, *trainer.optimizer.state.get(p, {}).values())
    ]


def _mixed(b: int = 5) -> Microbatch:
    return Microbatch(
        torch.tensor([[1, 2, 3, 4, b, 6, 7, 8]]),
        # Custom positions need not restart at the document boundary.
        packed=PackedDocuments((4, 4), torch.arange(8).view(1, -1)),
        adapter_slots=torch.tensor([0, 1]),
    )


def _scores(t: Trainer) -> None:
    # A's last output used to score B's first token despite the SFT mask.
    a, b = t.forward(_mixed()).logprobs, t.forward(_mixed(80)).logprobs
    assert a[0, 3].item() == b[0, 3].item() == 0
    # B changes the row counts of the CPU expert GEMMs. AVX2 rounds some
    # valid FP32 scores one ULP differently across those shapes.
    torch.testing.assert_close(a[0, :4], b[0, :4], atol=1e-6, rtol=0)
    torch.testing.assert_close(t.forward(_mixed()).logprobs, a, atol=0, rtol=0)

    # A prompt mask should preserve scores. Exercise the inverse permutation
    # and CP-inserted padding by comparing with independently scored rows.
    ids = torch.arange(1, 11).view(1, -1)
    widths = (3, 3, 4)
    slots = torch.tensor([1, 1, 0])
    docs = PackedDocuments.from_lengths(widths, "cpu")
    packed = Microbatch(ids, torch.zeros_like(ids, dtype=torch.bool), docs, slots)
    # The first candidate is the next token, except at document boundaries.
    labels = torch.stack((ids + 1, ids), -1)
    expected = []
    rows = zip(ids.split(widths, 1), labels.split(widths, 1), slots, strict=True)
    for row, targets, slot in rows:
        single = Microbatch(row, adapter_slots=slot[None], target_ids=targets)
        expected.append(t.forward(single).logprobs)
    scores = torch.cat(expected, 1)

    def objective(chunk: LossChunk) -> tuple[Tensor, dict[str, Tensor]]:
        tokens = chunk.gather(ids)
        assert not tokens[chunk.row_indices == -1].any()
        return -chunk.logprobs[chunk.mask].sum(), {"tokens": tokens}

    shifted = t.forward(packed, chunk_loss_fn=objective)
    next_scores = scores[:, :-1, 0].clone()
    next_scores[:, [2, 5]] = 0
    torch.testing.assert_close(shifted.logprobs, next_scores)
    assert shifted.metrics["tokens"].tolist() == [[1, 2, 0, 4, 5, 0, 7, 8, 9]]

    batch = Microbatch(ids, ids != 2, docs, slots, target_ids=labels)
    result = t.forward_backward(batch, chunk_loss_fn=objective)
    torch.testing.assert_close(result.logprobs, scores)
    torch.testing.assert_close(result.metrics["tokens"], ids)
    torch.testing.assert_close(result.loss, -scores[ids != 2].sum())
    counts = t._counts.clone()
    if t.context_group is not None:
        dist.all_reduce(counts, group=t.context_group)
    assert counts.tolist() == [8, 10]
    t.zero_grad()


def _updates(t: Trainer, rank: int) -> None:
    if rank or t.context_group is not None:
        with pytest.raises(ValueError, match="outside model vocabulary"):
            t.forward_backward(_mixed(700 if rank else 6))
        assert not t._counts.any()
    else:
        # The independent replica can finish before learning of its peer's error.
        t.forward_backward(_mixed())
        assert t._counts.all()
    t.zero_grad()

    buf = torch.tensor([0])
    batch = Microbatch(torch.tensor([[1, 2, 3, 4]]), adapter_slots=buf)
    buf[0] = 1
    t.forward_backward(batch)
    assert t._counts[0] > 0 and t._counts[1] == 0
    t.zero_grad()
    t.forward_backward(_mixed())
    with pytest.raises(ValueError, match="Inconsistent adapter"):
        t.optim_step(slot=rank)
    with pytest.raises(ValueError):
        t.optim_step(slot=2 if rank else 1)
    assert t._counts.sum() > 0
    # Both ranks agreed on the same set, so reduce each slot in canonical order.
    t.optim_step(slot=(1, 0) if rank else (0, 1))
    prev = [_state(t, i) for i in (0, 1)]
    t.forward_backward(_mixed())
    if rank == 1:
        grad = next(p.grad for p in t._params[1] if p.grad is not None)
        grad.fill_(float("nan"))
    metrics = t.optim_step(max_grad_norm=0.5)
    assert metrics.skipped_slots == (1,)
    assert metrics.updated_slots == (0,)
    assert 0 < metrics.grad_norm < float("inf")
    assert any(
        not torch.equal(u, v) for u, v in zip(prev[0], _state(t, 0), strict=True)
    )
    torch.testing.assert_close(_state(t, 1), prev[1], atol=0, rtol=0)
    assert not t._counts.any()

    t.forward_backward(_mixed())
    if rank == 0:
        grad = next(p.grad for p in t._params[1] if p.grad is not None)
        grad.fill_(float("inf"))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        t.optim_step(slot=1)
    assert t._counts[0] > 0 and t._counts[1] == 0
    torch.testing.assert_close(_state(t, 1), prev[1], atol=0, rtol=0)
    assert t.optim_step(slot=0).grad_norm > 0


def _failed_load(t: Trainer, rank: int, path: Path) -> None:
    t.save_adapter(path, slot=1, optimizer_state=True)
    t.forward_backward(Microbatch(torch.tensor([[1, 2, 3, 4]])))
    targets = t._counts.clone()
    original = _state(t, 0)
    grads = [p.grad.clone() for p in t._params[0] if p.grad is not None]
    with (
        patch(
            "safetensors.torch.load_file",
            side_effect=OSError("injected") if rank else load_file,
        ),
        pytest.raises(OSError if rank else RuntimeError),
    ):
        t.load_adapter(path, slot=0, optimizer_state=True)
    with pytest.raises(RuntimeError):
        t.load_adapter(path, slot=rank, optimizer_state=True)
    assert getattr(t.model, "lora_adapters")[0] == LoRAConfig(3)
    torch.testing.assert_close(original, _state(t, 0), atol=0, rtol=0)
    torch.testing.assert_close(t._counts, targets)
    torch.testing.assert_close(
        [p.grad for p in t._params[0] if p.grad is not None],
        grads,
        rtol=0,
        atol=0,
    )


@reference_attention()
@reference_ep()
def _faults(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=25),
    )
    try:
        for layout in (
            Parallelism(num_gpus=2),
            Parallelism(num_gpus=2, ep=2, cp=2, fsdp=2),
        ):
            torch.manual_seed(10)
            model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
            model.base_model_name_or_path = "unit-test"
            config = TrainingConfig(parallelism=layout, head_chunk_size=4)
            with Trainer(model, config) as t:
                with pytest.raises(RuntimeError, match="Inconsistent"):
                    t.add_adapter(LoRAConfig(3), slot=rank)
                for slot in (0, 1):
                    t.add_adapter(LoRAConfig(3 - slot), slot=slot, seed=slot)
                with pytest.raises(RuntimeError, match="Inconsistent"):
                    t.remove_adapter(slot=rank)
                _scores(t)
                _updates(t, rank)
                _failed_load(t, rank, root / f"saved-{layout.cp}")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_isolated_faults(tmp_path: Path) -> None:
    run_cpu_workers(_faults, tmp_path)


@reference_attention()
def test_standalone_step_rejects_bad_gradients() -> None:
    model = build_test_gpt_oss(lora_rank=4)
    batch = Microbatch(torch.tensor([[1, 2, 3, 4]]))
    with Trainer(model) as t:
        p = model.get_parameter("lm_head.lora_B.weight")
        initial = p.detach().clone()
        with (
            p.register_hook(lambda g: torch.full_like(g, float("nan"))),
            pytest.raises(FloatingPointError),
        ):
            sft_step(t, [batch])
        assert not t.optimizer.state and torch.equal(initial, p)
        assert sft_step(t, [batch]).grad_norm > 0


@pytest.mark.parametrize("reduction", list(LossReduction))
@reference_attention()
def test_masked_update_preserves_momentum(reduction: LossReduction) -> None:
    model = build_test_gpt_oss(lora_rank=4)
    ids = torch.arange(6)[None]
    valid = Microbatch(ids)
    masked = Microbatch(ids, loss_mask=torch.zeros_like(ids, dtype=torch.bool))
    with Trainer(model, loss_reduction=reduction) as trainer:
        trainer.forward_backward(
            valid, chunk_loss_fn=lambda chunk: chunk.logits.square().sum()
        )
        assert trainer.optim_step().updated_slots == (0,)
        before = _state(trainer, 0)

        def zero(chunk: LossChunk) -> Tensor:
            return chunk.logits.sum() * 0

        ignored = Microbatch(ids[:, :1], target_ids=torch.tensor([[IGNORE_INDEX]]))
        trainer.forward_backward(ignored, chunk_loss_fn=zero)
        trainer.forward_backward(masked, chunk_loss_fn=zero)
        assert trainer.optim_step(weight_decay=0.1).updated_slots == ()
        torch.testing.assert_close(_state(trainer, 0), before, atol=0, rtol=0)
        trainer.forward_backward(valid, chunk_loss_fn=zero)
        trainer.forward_backward(masked, chunk_loss_fn=zero)
        metrics = trainer.optim_step()
        assert metrics.grad_norm == 0 and metrics.updated_slots == (0,)
        assert any(
            not torch.equal(a, b)
            for a, b in zip(before, _state(trainer, 0), strict=True)
        )


@reference_attention()
def test_standalone_skips_masked_and_nonfinite_slots() -> None:
    model = build_test_gpt_oss(lora_adapters=[LoRAConfig(4), LoRAConfig(2)])
    ids = torch.arange(12).view(2, 6)
    slots = torch.tensor([0, 1])
    with Trainer(model) as trainer:
        sft_step(trainer, [Microbatch(ids, adapter_slots=slots)])
        before = _state(trainer, 1)
        batch = Microbatch(ids, loss_mask=ids < 6, adapter_slots=slots)
        assert sft_step(trainer, [batch]).target_tokens == 5
        torch.testing.assert_close(_state(trainer, 1), before, atol=0, rtol=0)
        with (
            trainer._params[1][0].register_hook(lambda g: g * float("nan")),
            pytest.warns(RuntimeWarning, match="nonfinite"),
        ):
            sft_step(trainer, [Microbatch(ids, adapter_slots=slots)])
        torch.testing.assert_close(_state(trainer, 1), before, atol=0, rtol=0)
