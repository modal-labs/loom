from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from loom._testing import as_replicas, build_test_gpt_oss, run_cpu_workers
from loom.engine import (
    Microbatch,
    PackedDocuments,
    _deterministic,
    _synchronize_local_gradients,
    _training_group,
    train_step,
)
from loom.kernels.rounding_rng import SeedGenerator
from loom.layers import LoRALinear
from loom.layers.head import chunked_target_logprobs
from loom.layers.lora_config import LoRAConfig
from loom.train import Trainer, temporary_update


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


def test_mixed_step_matches_separate_forwards_and_skips_inactive_adamw() -> None:
    torch.manual_seed(456)
    model = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 3
    )
    reference = deepcopy(model)
    # Keep first-step AdamW from amplifying FP32 reduction differences near zero.
    optim = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.2, eps=1e-4)
    ref_optim = torch.optim.AdamW(
        reference.parameters(), lr=0.01, weight_decay=0.2, eps=1e-4
    )
    ids = torch.tensor([[1, 2, 4, 7], [9, 8, 6, 3]])
    # Slot 2 becomes inactive after it already has momentum and nonzero weights.
    for slots in (torch.tensor([2, 2]), torch.tensor([1, 0])):
        batch = Microbatch(ids, adapter_slots=slots)
        train_step(model, optim, [batch], head_chunk_size=3)
        ref_optim.zero_grad(set_to_none=True)
        for i, slot in enumerate(slots):
            row = ids[i : i + 1]
            logits = reference(row, adapter_slots=torch.full_like(row, slot))
            (F.cross_entropy(logits[0, :-1], row[0, 1:]) / len(slots)).backward()
        ref_optim.step()
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(p, q, rtol=1e-5, atol=2e-6)
    for layer in model.modules():
        if isinstance(layer, LoRALinear) and layer.num_adapters == 3:
            w = layer.adapter_for_slot(2).lora_A.weight
            assert w.grad is None
            assert optim.state[w]["step"].item() == 1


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


def _distributed_adapter_update(rank: int, store: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(819)
        model = build_test_gpt_oss(
            lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 4
        )
        reference = deepcopy(model)
        runner = as_replicas(model)
        all_batches = [
            [
                Microbatch(
                    torch.tensor([[1, source + 3, 5]]),
                    adapter_slots=torch.tensor([slot]),
                )
                for slot in (source + 1, 0)
            ]
            for source in range(2)
        ]
        train_step(
            runner, torch.optim.SGD(model.parameters(), lr=0.1), all_batches[rank]
        )
        train_step(
            reference,
            torch.optim.SGD(reference.parameters(), lr=0.1),
            all_batches[0] + all_batches[1],
        )
        assert_update_agrees(model, reference)
    finally:
        dist.destroy_process_group()


def test_adapter_gradients_accumulate_across_disjoint_replicas(tmp_path: Path) -> None:
    run_cpu_workers(_distributed_adapter_update, str(tmp_path / "store"))


def _run_distributed_update(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(3)
        model = TokenClassifier()
        reference = deepcopy(model)
        runner = as_replicas(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected = reference_update(
            reference,
            torch.optim.SGD(reference.parameters(), lr=0.1),
            batches_for_rank(0) + batches_for_rank(1),
        )
        result = train_step(
            runner, optimizer, batches_for_rank(rank), head_chunk_size=2
        )
        assert result.target_tokens == 5
        assert result.loss == pytest.approx(expected, rel=1e-6)
        assert_update_agrees(model, reference)
        assert result.grad_norm == pytest.approx(_grad_norm(reference))
        assert _training_group(deepcopy(runner)) is dist.group.WORLD
    finally:
        dist.destroy_process_group()
    # The mark holds no group, so the model trains alone once the world is gone.
    assert _training_group(runner) is None


def test_two_rank_accumulation_with_empty_local_targets(tmp_path: Path) -> None:
    run_cpu_workers(_run_distributed_update, (tmp_path / "rendezvous").as_uri())


def _reduce_lone_buckets(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        # One tensor per dtype gives each gradient its own bucket.
        leaves = [
            nn.Parameter(torch.zeros(3, 4)),
            nn.Parameter(torch.zeros(4, 3, dtype=torch.float64).t()),
            nn.Parameter(torch.zeros(5, dtype=torch.bfloat16)),
        ]
        for leaf in leaves[: 2 + rank]:
            leaf.grad = torch.full_like(leaf, 2.0 + 4 * rank)
        packed = leaves[1].grad
        assert packed is not None and not packed.is_contiguous()
        _synchronize_local_gradients(leaves, set(), None, dist.group.WORLD)
        # The first is reduced where it is. The second needs a contiguous copy.
        for leaf, mean in zip(leaves, (4.0, 4.0, 3.0), strict=True):
            assert leaf.grad is not None
            assert torch.equal(leaf.grad, torch.full_like(leaf, mean))
    finally:
        dist.destroy_process_group()


def test_lone_gradients_average_in_place_across_replicas(tmp_path: Path) -> None:
    run_cpu_workers(_reduce_lone_buckets, (tmp_path / "rendezvous").as_uri())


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
