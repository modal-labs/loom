from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from loom._testing import build_test_gpt_oss
from loom.engine import (
    Microbatch,
    PackedDocuments,
    _align_packed_batch,
    _deterministic,
    _deterministic_training,
    train_step,
)
from loom.kernels.attention._testing import reference_attention
from loom.kernels.rounding_rng import SeedGenerator
from loom.layers.head import chunked_target_logprobs
from loom.train import Trainer, TrainingConfig, sft_step, temporary_update


class TokenClassifier(nn.Module):
    rounding_rng: SeedGenerator

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(17, 5)
        self.head = nn.Linear(5, 17)

    def forward(self, ids: torch.Tensor, *, head_chunk_size: int = 0) -> torch.Tensor:
        hidden = self.embedding(ids)
        if head_chunk_size:
            return chunked_target_logprobs(hidden, self.head, ids, head_chunk_size)
        return self.head(hidden)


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
    assert (
        _align_packed_batch(batch, alignment=4, pad_token_id=0).sr_seed == batch.sr_seed
    )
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
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[Microbatch],
) -> float:
    # Form one CE over all explicitly selected rows from all ranks and microbatches.
    predictions, targets = [], []
    for batch in batches:
        ids = batch.input_ids
        mask = (
            torch.ones_like(ids, dtype=torch.bool)
            if batch.loss_mask is None
            else batch.loss_mask
        )
        predictions.append(model(ids)[:, :-1][mask[:, 1:]])
        targets.append(ids[:, 1:][mask[:, 1:]])
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(torch.cat(predictions), torch.cat(targets))
    loss.backward()
    optimizer.step()
    return loss.item()


def assert_update_agrees(model: torch.nn.Module, reference: torch.nn.Module) -> None:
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

    def observe(
        module: nn.Module, inputs: tuple, kwargs: dict, output: torch.Tensor
    ) -> None:
        calls.append((kwargs.get("head_chunk_size", 0), output.shape))

    with (
        Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer,
        model.register_forward_hook(observe, with_kwargs=True),
    ):
        trainer.forward_backward(batch)
        trainer.zero_grad()
        sft_step(trainer, [batch])
        train_step(model, trainer.optimizer, [batch], head_chunk_size=chunk)
    # The chunked SFT head returns a scalar loss directly.
    shape = () if expected else (1, 8, model.vocab_size)
    assert calls == [(expected, shape)] * 3


@pytest.mark.parametrize("chunk", [None, 0, 3])
@reference_attention()
def test_scoring_and_custom_loss_head_without_cp(chunk: int | None) -> None:
    model = build_test_gpt_oss(lora_rank=4)
    ids = torch.arange(8)[None]
    batch = Microbatch(ids)
    with Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer:
        with torch.no_grad():
            expected = model(ids)
            if chunk:
                expected = (
                    expected[:, :-1]
                    .log_softmax(-1)
                    .gather(-1, ids[:, 1:, None])
                    .squeeze(-1)
                )

        def objective(output: torch.Tensor, local_batch: dict) -> torch.Tensor:
            torch.testing.assert_close(output, expected)
            return output.sum()

        torch.testing.assert_close(trainer.forward(batch), expected)
        trainer.forward_backward(batch, objective)


def test_sft_defaults_to_logits_for_plain_modules() -> None:
    model = nn.Embedding(8, 8)
    batch = Microbatch(torch.arange(8)[None])
    result = train_step(model, torch.optim.SGD(model.parameters()), [batch])
    assert result.target_tokens == 7


@pytest.mark.parametrize("chunk", [0, 3])
def test_masked_accumulation_matches_one_update(chunk: int) -> None:
    torch.manual_seed(1)
    model = TokenClassifier()
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
    batches = batches_for_rank(0)
    model.rounding_rng = SeedGenerator(17)
    cursor = model.rounding_rng.state_dict()
    torch_state = torch.get_rng_state()

    def draw_randomness(
        module: TokenClassifier, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        module.rounding_rng.reserve_rounding(inputs[0].numel())
        torch.rand(1)

    # A warmup precedes the first update. The second replay sees live AdamW moments.
    for step in range(2):
        with (
            model.register_forward_pre_hook(draw_randomness),
            temporary_update(model, optimizer) as scratch,
        ):
            train_step(model, scratch, batches, head_chunk_size=chunk)
        assert model.rounding_rng.state_dict() == cursor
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
    model = nn.Linear(2, 3)
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
    batches: list[dict[str, object]] = [
        {"features": torch.randn(2, 2), "weight": -0.5, "uid": "a"},
        {"features": torch.randn(1, 2), "weight": 2.0, "uid": "b"},
    ]

    calls = []

    def forward(module: nn.Module, batch: dict) -> torch.Tensor:
        # FlashAttention chooses its backward reduction order during forward.
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert not _deterministic.fill_uninitialized_memory
        calls.append(torch.is_grad_enabled())
        return module(batch["features"])

    runner = Trainer[dict]._from_prepared(model, optimizer, forward_fn=forward)

    def score(logits: torch.Tensor, batch: dict[str, object]) -> dict[str, object]:
        assert not logits.requires_grad
        return {"uid": batch["uid"], "logits": logits}

    scores = [score(runner.forward(batch), batch) for batch in batches]
    assert torch.get_deterministic_debug_mode() == previous_mode
    assert calls == [False, False]
    for batch, entry in zip(batches, scores, strict=True):
        assert entry["uid"] == batch["uid"]
        torch.testing.assert_close(entry["logits"], model(batch["features"]))

    def objective(
        logits: torch.Tensor, batch: dict[str, object]
    ) -> tuple[torch.Tensor, dict[str, object]]:
        # The closure supplies an arbitrary objective with its own step-wide scale.
        weight = batch["weight"]
        assert isinstance(weight, float)
        return logits.square().sum() * weight, {"uid": batch["uid"]}

    processed = []

    def lazy_batches() -> Iterator[dict[str, object]]:
        for batch in batches:
            yield batch
            assert (
                processed[-1] == batch["uid"]
            )  # preserve the producer's context through backward

    def record_objective(
        logits: torch.Tensor, batch: dict[str, object]
    ) -> tuple[torch.Tensor, dict[str, object]]:
        logits.register_hook(lambda _: processed.append(batch["uid"]))
        return objective(logits, batch)

    runner.zero_grad()
    logs = [
        runner.forward_backward(batch, record_objective) for batch in lazy_batches()
    ]
    assert torch.get_deterministic_debug_mode() == previous_mode
    assert calls == [False, False, True, True]
    assert logs == [{"uid": "a"}, {"uid": "b"}]
    loss = torch.stack(
        [objective(reference(batch["features"]), batch)[0] for batch in batches]
    ).sum()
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
