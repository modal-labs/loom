from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from loom.engine import Microbatch, StepRunner, chunked_target_logprobs, train_step


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(17, 5)
        self.head = nn.Linear(5, 17)

    def forward(self, ids, *, head_chunk_size=0):
        hidden = self.embedding(ids)
        if head_chunk_size:
            return chunked_target_logprobs(hidden, self.head, ids, head_chunk_size)
        return self.head(hidden)


def batches_for_rank(rank):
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


def reference_update(model, optimizer, batches):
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


def assert_update_agrees(model, reference):
    for updated, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(updated.grad, expected.grad)
        torch.testing.assert_close(updated, expected)


@pytest.mark.parametrize("chunk", [0, 3])
def test_masked_accumulation_matches_one_update(chunk):
    torch.manual_seed(1)
    model = TinyLM()
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
    batches = batches_for_rank(0)
    for _ in range(2):
        expected = reference_update(reference, reference_optimizer, batches)
        result = train_step(model, optimizer, batches, head_chunk_size=chunk)
        assert result.target_tokens == 5
        assert result.loss == pytest.approx(expected, rel=1e-6)
        assert (
            result.total_ms
            >= result.forward_ms + result.backward_ms + result.optimizer_ms
        )
        assert_update_agrees(model, reference)


def test_chunked_scores_match_log_softmax():
    torch.manual_seed(2)
    model = TinyLM()
    ids = torch.tensor([[0, 1, 3, 5], [0, 4, 2, 8]])
    expected = (
        model(ids)[:, :-1].log_softmax(dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    )
    torch.testing.assert_close(model(ids, head_chunk_size=4), expected)


def test_zero_targets_rejected_before_optimizer_step():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match="at least one selected"):
        train_step(model, optimizer, batches_for_rank(1))
    assert not optimizer.state


def _run_distributed_update(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(3)
        model = TinyLM()
        reference = deepcopy(model)
        ddp = DistributedDataParallel(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected = reference_update(
            reference,
            torch.optim.SGD(reference.parameters(), lr=0.1),
            batches_for_rank(0) + batches_for_rank(1),
        )
        result = train_step(ddp, optimizer, batches_for_rank(rank), head_chunk_size=2)
        assert result.target_tokens == 5
        assert result.loss == pytest.approx(expected, rel=1e-6)
        assert_update_agrees(model, reference)
        expected_norm = torch.cat(
            [p.grad.flatten() for p in reference.parameters()]
        ).norm()
        assert result.grad_norm == pytest.approx(expected_norm.item())
    finally:
        dist.destroy_process_group()


def test_two_rank_accumulation_with_empty_local_targets(tmp_path):
    mp.spawn(
        _run_distributed_update, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


def test_actor_callbacks_control_objective_and_update():
    torch.manual_seed(10)
    model = nn.Linear(2, 3)
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    batches = [
        {"features": torch.randn(2, 2), "weight": -0.5, "uid": "a"},
        {"features": torch.randn(1, 2), "weight": 2.0, "uid": "b"},
    ]
    runner = StepRunner(
        model, optimizer, forward_fn=lambda module, batch: module(batch["features"])
    )

    def score(logits, batch):
        assert not torch.is_grad_enabled() and not logits.requires_grad
        return {"uid": batch["uid"], "logits": logits}

    scores = runner.forward_only_step(iter(batches), score)
    for batch, entry in zip(batches, scores, strict=True):
        assert entry["uid"] == batch["uid"]
        torch.testing.assert_close(entry["logits"], model(batch["features"]))

    def objective(logits, batch):
        # The closure supplies an arbitrary objective with its own step-wide scale.
        return logits.square().sum() * batch["weight"], {"uid": batch["uid"]}

    processed = []

    def lazy_batches():
        for batch in batches:
            yield batch
            assert (
                processed[-1] == batch["uid"]
            )  # preserve the producer's context through backward

    def record_objective(logits, batch):
        logits.register_hook(lambda _: processed.append(batch["uid"]))
        return objective(logits, batch)

    runner.zero_grad()
    logs = runner.forward_backward_step(lazy_batches(), record_objective)
    assert logs == [{"uid": "a"}, {"uid": "b"}]
    loss = sum(objective(reference(batch["features"]), batch)[0] for batch in batches)
    loss.backward()
    # No weights have changed until apply_step and the closure's scale is exact.
    assert_update_agrees(model, reference)
    expected_norm = (
        torch.cat([p.grad.flatten() for p in reference.parameters()]).norm().item()
    )
    metrics = runner.apply_step()
    reference_optimizer.step()
    assert metrics.grad_norm == pytest.approx(expected_norm)
    assert metrics.extra_metrics == {}
    assert_update_agrees(model, reference)
    runner.zero_grad()
    assert all(p.grad is None for p in model.parameters())
