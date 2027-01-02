from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loom import IGNORE_INDEX, LoRAConfig, LossChunk
from loom._sft import sft_step
from loom._testing import build_test_gpt_oss, train_step
from loom.engine import (
    Microbatch,
    PackedDocuments,
    _align_packed_batch,
    _deterministic,
    _deterministic_training,
    prepare_microbatch,
)
from loom.flops import FlopBatch, FlopCount
from loom.kernels.attention._testing import reference_attention
from loom.layers.context import TokenLayout
from loom.models.base import Model
from loom.multimodal import ImageBatch
from loom.optimizer import AdamW
from loom.train import Trainer, TrainingConfig, temporary_update


class TokenClassifier(Model):
    vocab_size = 17
    lm_head: nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(self.vocab_size, 5)
        self.lm_head = nn.Linear(5, self.vocab_size)

    def _forward_hidden(
        self, input_ids: Tensor, layout: TokenLayout, images: ImageBatch | None
    ) -> Tensor:
        return self.embedding(input_ids)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        return batch.gemm(
            batch.tokens,
            self.embedding.embedding_dim,
            self.vocab_size,
            input_grad=True,
            weight_grad=True,
        )


def test_packed_loss_excludes_padding_and_document_boundaries() -> None:
    packed = PackedDocuments.from_lengths((4, 4, 2), "cpu", real_lengths=(2, 3, 0))
    ids = torch.arange(10).view(1, -1)
    batch = Microbatch(ids, packed=packed)
    assert ids[batch.loss_mask].tolist() == [1, 5, 6]
    masked = Microbatch(ids, packed=packed, loss_mask=ids.ne(5))
    assert ids[masked.loss_mask].tolist() == [1, 6]


def test_sr_seed_survives_padding() -> None:
    ids = torch.arange(12).view(1, -1)
    packed = PackedDocuments.from_lengths((2, 7, 3), "cpu")
    batch = Microbatch(ids, packed=packed, sr_seed=2**64 - 1)
    padded, _ = _align_packed_batch(batch, alignment=4, pad_token_id=0)
    assert padded.sr_seed == batch.sr_seed
    for invalid in (-1, 2**64, True):
        with pytest.raises(ValueError, match="sr_seed"):
            Microbatch(ids, sr_seed=invalid)


def test_packed_microbatch_expands_document_slots_including_physical_padding() -> None:
    packed = PackedDocuments.from_lengths([4, 2, 3], device="cpu")
    ids = torch.arange(9).view(1, -1)
    batch = Microbatch(ids, packed=packed, adapter_slots=torch.tensor([2, 0, 1]))
    assert batch._token_slots is not None
    assert batch._token_slots.tolist() == [[2, 2, 2, 2, 0, 0, 1, 1, 1]]
    # The public field stays as given, so a batch can be rebuilt from its fields.
    masked = replace(batch, loss_mask=ids.ne(5))
    assert masked.adapter_slots is batch.adapter_slots and masked._slots == (2, 0, 1)
    # Tokens of one document cannot use different adapters.
    for slots in (torch.tensor([2, 0]), torch.tensor([[2] * 4 + [0] * 2 + [1] * 3])):
        with pytest.raises(ValueError, match="one adapter slot per document"):
            Microbatch(ids, packed=packed, adapter_slots=slots)
    with pytest.raises(ValueError, match="one adapter slot per document"):
        Microbatch(ids, adapter_slots=torch.zeros_like(ids))


def _grad_norm(model: nn.Module) -> float:
    grads = []
    for p in model.parameters():
        assert p.grad is not None
        grads.append(p.grad.flatten())
    return torch.cat(grads).norm().item()


def batches_for_rank(rank: int) -> list[Microbatch]:
    if rank == 0:
        return [
            Microbatch(
                torch.tensor([[0, 2, 3, 12]]),
                torch.tensor([[True, False, True, False]]),
            ),
            Microbatch(torch.tensor([[1, 0, 4], [5, 1, 6]])),
        ]
    return [
        Microbatch(torch.tensor([[0, 9]]), torch.tensor([[False, False]])),
        Microbatch(
            torch.tensor([[7, 1, 2, 8]]), torch.tensor([[True, False, False, False]])
        ),
    ]


def reference_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[Microbatch],
) -> float:
    # Form one CE over all explicitly selected rows from all ranks and microbatches.
    predictions, targets = [], []
    for batch in batches:
        ids = batch.input_ids
        mask = batch.loss_mask
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        predictions.append(model(ids)[:, :-1][mask[:, 1:]])
        targets.append(ids[:, 1:][mask[:, 1:]])
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(torch.cat(predictions), torch.cat(targets))
    loss.backward()
    optimizer.step()
    return loss.item()


def assert_update_agrees(model: nn.Module, reference: nn.Module) -> None:
    for updated, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(updated.grad, expected.grad)
        torch.testing.assert_close(updated, expected)


@pytest.mark.parametrize(("chunk", "expected"), [(None, 4096), (0, 0), (3, 3)])
@reference_attention()
def test_sft_head_chunk_size_without_cp(chunk: int | None, expected: int) -> None:
    model = build_test_gpt_oss(lora_rank=4)
    batch = Microbatch(torch.arange(8)[None])
    calls = []

    def observe(module: nn.Module, inputs: tuple, kwargs: dict, output: Tensor) -> None:
        calls.append((kwargs.get("head_chunk_size", 0), output.shape))

    with (
        Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer,
        model.register_forward_hook(observe, with_kwargs=True),
    ):
        cpu_rng = torch.get_rng_state()
        trainer.forward_backward(batch)
        trainer.zero_grad()
        sft_step(trainer, [batch])
        train_step(model, trainer.optimizer, [batch], head_chunk_size=chunk)
        assert torch.equal(torch.get_rng_state(), cpu_rng)
    # The chunked SFT head returns a scalar loss directly.
    shape = () if expected else (1, 8, model.vocab_size)
    assert calls == [(expected, shape)] * 3


@pytest.mark.parametrize("chunk", [None, 0, 3])
@reference_attention()
def test_scoring_and_custom_loss_head_without_cp(chunk: int | None) -> None:
    ids = torch.arange(16).view(2, 8)
    mask = ids % 3 != 0
    batch = Microbatch(ids, mask)
    prepared = prepare_microbatch(batch, None)
    layout = prepared["layout"]
    docs = PackedDocuments.from_lengths((8, 8), "cpu")
    assert layout.cp is None and layout.documents.physical_lengths == (8, 8)
    assert torch.equal(layout.documents.position_ids, docs.position_ids)
    assert torch.equal(prepared["input_ids"], ids.view(1, 16))

    model = build_test_gpt_oss(lora_rank=4)
    with Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer:
        with torch.no_grad():
            logits = torch.cat([model(row) for row in ids.split(1)])
            expected = (
                logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            )

        def objective(part: LossChunk) -> Tensor:
            torch.testing.assert_close(part.logits, part.gather(logits))
            torch.testing.assert_close(
                part.logprobs, part.gather(F.pad(expected, (0, 1)))
            )
            return part.logprobs[part.mask].sum()

        # Prompt masks keep scores. The last token of each row has no successor.
        result = trainer.forward(batch)
        torch.testing.assert_close(result.logprobs, expected)
        torch.testing.assert_close(result.loss, -expected[mask[:, 1:]].sum())
        packed = trainer.forward(Microbatch(ids.view(1, -1), mask.view(1, -1), docs))
        assert packed.logprobs[0, 7] == 0
        torch.testing.assert_close(
            packed.logprobs[0, docs.target_mask()[0, 1:]], expected.flatten()
        )
        torch.testing.assert_close(packed.loss, result.loss)
        custom = trainer.forward_backward(batch, chunk_loss_fn=objective)
        torch.testing.assert_close(custom.logprobs, expected)
        torch.testing.assert_close(custom.loss, -result.loss)


@pytest.mark.parametrize("slots", [(0, 1), (1, 0)])
@reference_attention()
def test_packed_candidates_restore_adapter_order(slots: tuple[int, int]) -> None:
    torch.manual_seed(43)
    model = build_test_gpt_oss(lora_adapters=[LoRAConfig(2), LoRAConfig(3)])
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        for p in params:
            p.normal_(std=0.03)
    runner = Trainer._from_prepared(model, AdamW(params))
    ids = torch.arange(16).view(2, 8)
    targets = torch.stack((ids + 1, ids + 2), -1)
    targets[0, 2, 1] = IGNORE_INDEX
    weights = torch.arange(1, 33).float().view_as(targets)
    mask = weights % 4 != 0
    adapters = torch.tensor(slots)
    batch = Microbatch(ids, loss_mask=mask, target_ids=targets, adapter_slots=adapters)

    def objective(chunk: LossChunk) -> tuple[Tensor, dict[str, Tensor]]:
        local = chunk.gather(weights)
        loss = (-local * chunk.logprobs).masked_fill(~chunk.mask, 0).sum()
        return loss, {"weights": local, "valid": chunk.mask}

    result = runner.forward_backward(batch, chunk_loss_fn=objective)
    valid = mask & (targets != IGNORE_INDEX)
    assert torch.equal(result.metrics["weights"], weights)
    assert torch.equal(result.metrics["valid"], valid)
    rows = []
    for row, target, slot in zip(ids, targets, adapters, strict=True):
        single = Microbatch(
            row[None], target_ids=target[None], adapter_slots=slot[None]
        )
        rows.append(runner.forward(single).logprobs)
    solo = torch.cat(rows)
    torch.testing.assert_close(result.logprobs, solo)
    torch.testing.assert_close(result.loss, -(solo * weights)[valid].sum())


def test_microbatch_execution_requires_a_loom_model() -> None:
    model = nn.Embedding(8, 8)
    batch = Microbatch(torch.arange(8)[None])
    with pytest.raises(TypeError, match="Model"):
        Trainer._from_prepared(model, None).forward(batch)
    with pytest.raises(TypeError, match="Model"):
        train_step(model, torch.optim.SGD(model.parameters()), [batch])


@pytest.mark.parametrize("chunk", [0, 3])
def test_masked_accumulation_matches_one_update(chunk: int) -> None:
    torch.manual_seed(1)
    model = TokenClassifier()
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
    batches = batches_for_rank(0)
    torch_state = torch.get_rng_state()

    # A warmup precedes the first update. The second replay sees live AdamW moments.
    for step in range(2):
        with temporary_update(model, optimizer) as scratch:
            torch.rand(1)
            train_step(model, scratch, batches, head_chunk_size=chunk)
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert bool(optimizer.state) == bool(step)
        assert all(p.grad is None for p in model.parameters())
        expected = reference_update(reference, reference_optimizer, batches)
        result = train_step(model, optimizer, batches, head_chunk_size=chunk)
        assert result.target_tokens == 5
        assert result.loss == pytest.approx(expected, rel=1e-6)
        assert (
            result.total_ms
            >= result.forward_ms + result.backward_ms + result.optimizer_ms
        )
        assert_update_agrees(model, reference)


def test_zero_targets_rejected_before_optimizer_step() -> None:
    model = TokenClassifier()
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match="at least one selected"):
        train_step(model, optimizer, batches_for_rank(1))
    assert not optimizer.state


@pytest.mark.gpu
def test_training_restores_matmul_options_on_error() -> None:
    cuda = torch.backends.cuda

    def settings() -> tuple[object, bool, bool]:
        return (
            cuda.preferred_blas_library(),
            cuda.matmul.allow_bf16_reduced_precision_reduction,
            cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
        )

    torch.cuda.init()
    previous = settings()
    with pytest.raises(RuntimeError, match="injected"), _deterministic_training():
        assert settings()[1:] == (False, False)
        raise RuntimeError("injected")
    assert settings() == previous


def test_actor_callbacks_control_objective_and_update() -> None:
    previous_mode = torch.get_deterministic_debug_mode()
    previous_fill = _deterministic.fill_uninitialized_memory
    torch.manual_seed(10)
    model = TokenClassifier()
    reference = deepcopy(model)
    optimizer = AdamW(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
    batches: list[dict] = [
        {"features": torch.randint(8, (2, 2)), "weight": -0.5, "uid": "a"},
        {"features": torch.randint(8, (1, 2)), "weight": 2.0, "uid": "b"},
    ]

    calls = []

    def observe(module: nn.Module, inputs: tuple) -> None:
        # FlashAttention chooses its backward reduction order during forward.
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert not _deterministic.fill_uninitialized_memory
        calls.append(torch.is_grad_enabled())

    model.register_forward_pre_hook(observe)
    runner = Trainer._from_prepared(model, optimizer)

    def inputs(batch: dict) -> Microbatch:
        return Microbatch(batch["features"], target_ids=batch["features"])

    def score(chunk: LossChunk) -> tuple[Tensor, dict[str, Tensor]]:
        assert not chunk.logits.requires_grad
        return chunk.logprobs.sum(), {"logits": chunk.logits}

    scores = [runner.forward(inputs(batch), chunk_loss_fn=score) for batch in batches]
    assert torch.get_deterministic_debug_mode() == previous_mode
    assert calls == [False, False]
    for batch, entry in zip(batches, scores, strict=True):
        torch.testing.assert_close(
            entry.metrics["logits"], reference(batch["features"])
        )

    def objective(logits: Tensor, batch: dict) -> Tensor:
        # The closure supplies an arbitrary objective with its own step-wide scale.
        return logits.square().sum() * batch["weight"]

    processed = []

    runner.zero_grad()
    results = []
    for batch in batches:

        def record_objective(chunk: LossChunk, current: dict = batch) -> Tensor:
            chunk.logits.register_hook(lambda _: processed.append(current["uid"]))
            return objective(chunk.logits, current)

        results.append(
            runner.forward_backward(inputs(batch), chunk_loss_fn=record_objective)
        )
        # The producer can advance as soon as this batch's backward finishes.
        assert processed[-1] == batch["uid"]
    assert torch.get_deterministic_debug_mode() == previous_mode
    assert calls == [False, False, True, True]
    assert processed == ["a", "b"]
    loss = torch.stack(
        [objective(reference(batch["features"]), batch) for batch in batches]
    ).sum()
    torch.testing.assert_close(
        torch.stack([entry.loss for entry in results]).sum(), loss
    )
    loss.backward()
    # No weights have changed until optim_step and the closure's scale is exact.
    assert_update_agrees(model, reference)
    expected_norm = _grad_norm(reference)
    metrics = runner.optim_step()
    assert torch.get_deterministic_debug_mode() == previous_mode
    assert _deterministic.fill_uninitialized_memory == previous_fill
    reference_optimizer.step()
    reference_optimizer.zero_grad(set_to_none=True)
    assert metrics.grad_norm == pytest.approx(expected_norm)
    assert metrics.extra_metrics == {}
    assert_update_agrees(model, reference)
    assert all(p.grad is None for p in model.parameters())
