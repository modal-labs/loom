"""Compare the trainer's chunked losses with one full vocabulary projection."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import Tensor

from loom import IGNORE_INDEX, LossChunk, Microbatch, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention


@pytest.mark.parametrize("custom", [False, True])
@reference_attention()
def test_candidate_loss_matches_full_projection(custom: bool) -> None:
    model = build_test_gpt_oss(lora_rank=4)
    model.logit_scale, model.logit_softcap = 0.35, 1.7
    reference = deepcopy(model)
    ids = torch.arange(10).view(2, 5)
    labels = torch.stack((ids, ids, ids + 1), -1)
    labels[0, 3, 1] = IGNORE_INDEX
    mask = labels % 3 != 0
    batch = Microbatch(ids, mask, target_ids=labels)
    weights = torch.linspace(-1, 1, labels.numel()).view_as(labels)

    def weighted_ce(chunk: LossChunk) -> tuple[Tensor, dict[str, Tensor]]:
        losses = -chunk.logprobs * chunk.gather(weights)
        return losses[chunk.mask].sum(), {"losses": losses}

    logits = reference(ids)
    scores = logits.log_softmax(-1).gather(-1, labels.clamp_min(0))
    scores = scores.masked_fill(labels == IGNORE_INDEX, 0)
    valid = mask & (labels != IGNORE_INDEX)
    losses = -scores * weights if custom else -scores
    loss = losses[valid].sum()
    loss.backward()

    with Trainer(model, TrainingConfig(head_chunk_size=4)) as trainer:
        for run in (trainer.forward, trainer.forward_backward):
            result = run(batch, chunk_loss_fn=weighted_ce if custom else None)
            torch.testing.assert_close(result.logprobs, scores)
            torch.testing.assert_close(result.loss, loss)
            assert not result.logprobs.requires_grad and not result.loss.requires_grad
            if custom:
                torch.testing.assert_close(result.metrics["losses"], losses)
                assert not result.metrics["losses"].requires_grad
        assert trainer._counts.item() == valid.sum()
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.grad, reference.get_parameter(name).grad)


@reference_attention()
def test_invalid_targets_and_losses() -> None:
    model = build_test_gpt_oss(lora_rank=2)
    ids = torch.arange(5)[None]
    batch = Microbatch(ids)
    with Trainer(model, TrainingConfig(head_chunk_size=2)) as trainer:
        with pytest.raises(ValueError, match="outside model vocabulary"):
            trainer.forward(Microbatch(ids, target_ids=ids - 1))
        with pytest.raises(ValueError, match="scalar"):
            trainer.forward(batch, chunk_loss_fn=lambda c: c.logprobs)
        with pytest.raises(ValueError, match="differentiable"):
            trainer.forward_backward(
                batch, chunk_loss_fn=lambda c: c.logprobs.detach().sum()
            )
        with pytest.raises(ValueError, match="per row"):
            trainer.forward(
                batch,
                chunk_loss_fn=lambda c: (c.logprobs.sum(), {"x": c.logits.mean()}),
            )
        model.supports_chunked_sft = False
        with pytest.raises(ValueError, match="head_chunk_size=0"):
            trainer.forward(batch, chunk_loss_fn=lambda c: c.logprobs.sum())


@pytest.mark.gpu(sm_min=90)
def test_cuda_weighted_ce_replay_and_batch_invariance() -> None:
    from loom.models._testing_batch_invariance import make_model

    device = torch.device("cuda", torch.cuda.current_device())
    ids = torch.arange(160, device=device)[None]
    labels = torch.stack((ids + 1, ids + 3), dim=-1)
    weights = torch.linspace(-1, 1, labels.numel(), device=device).view_as(labels)
    batch = Microbatch(
        ids,
        ids % 3 != 0,
        packed=PackedDocuments.from_lengths((113, 47), device),
        adapter_slots=torch.tensor([1, 0]),
        target_ids=labels,
        sr_seed=123,
    )
    alone = Microbatch(
        ids[:, :113], adapter_slots=torch.tensor([1]), target_ids=labels[:, :113]
    )

    def weighted_ce(chunk: LossChunk) -> Tensor:
        losses = -chunk.logprobs * chunk.gather(weights)
        return losses.masked_fill(~chunk.mask, 0).sum()

    model = make_model("qwen3", device)
    with Trainer(model, TrainingConfig(head_chunk_size=64)) as trainer:
        expected = trainer.forward(alone).logprobs

        def run() -> tuple[Tensor, Tensor, Tensor]:
            trainer.zero_grad()
            result = trainer.forward_backward(batch, chunk_loss_fn=weighted_ce)
            assert torch.equal(result.logprobs[:, :113], expected)
            grads = torch.cat(
                [p.grad.flatten() for p in model.parameters() if p.grad is not None]
            )
            assert grads.isfinite().all() and grads.count_nonzero()
            return result.loss, result.logprobs, grads

        for a, b in zip(run(), run(), strict=True):
            assert torch.equal(
                a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
            )
