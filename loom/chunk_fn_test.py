"""Compare custom chunked objectives with unchunked, single-document training."""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.parallelism import expert_shards
from loom.train import ActivationCheckpointing


@reference_attention()
def test_shifted_diagnostics_restore_document_order_and_gradients() -> None:
    torch.manual_seed(81)
    model = build_test_gpt_oss(lora_adapters=[LoRAConfig(2), LoRAConfig(3)])
    model.vocab_size = 503
    model.logit_softcap = 0.25
    serial = deepcopy(model)
    ids = torch.arange(1, 9)[None]
    batch = Microbatch(
        ids,
        packed=PackedDocuments.from_lengths((3, 5), "cpu"),
        adapter_slots=torch.tensor([1, 0]),
        aux={"weight": ids.float()},
    )

    def diagnostics(logits: Tensor, chunk: dict) -> Tensor:
        assert logits.dtype == torch.float32 and logits.shape[1] == 503
        assert 0 < len(logits) <= 2
        labels = chunk["target_ids"]
        logp = logits.log_softmax(-1)
        nll = -logp.gather(1, labels[:, None]).squeeze(1) * chunk["aux"]["weight"]
        entropy = -(logp.exp() * logp).sum(-1)
        return torch.stack((nll, entropy), -1)

    def objective(values: Tensor, local: dict) -> Tensor:
        assert local["input_ids"].tolist() == [[4, 5, 6, 7, 8, 1, 2, 3]]
        nll, entropy = values.unbind(-1)
        return (nll - 0.1 * entropy)[local["target_mask"]].sum()

    pieces = []
    for row, slot in zip(ids.split((3, 5), 1), (1, 0), strict=True):
        logits = serial(row, adapter_slots=torch.full_like(row, slot))[:, :-1]
        labels = row[:, 1:]
        nll = -logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
        entropy = torch.distributions.Categorical(logits=logits).entropy()
        pieces.append(torch.stack((nll * labels, entropy), -1))
    expected = torch.cat((pieces[0], torch.zeros(1, 1, 2), pieces[1]), 1)
    (expected[..., 0] - 0.1 * expected[..., 1]).sum().backward()
    with Trainer(model, TrainingConfig(head_chunk_size=2)) as trainer:
        torch.testing.assert_close(
            trainer.forward(batch, chunk_fn=diagnostics), expected
        )
        trainer.forward_backward(batch, objective, chunk_fn=diagnostics)
        for name, param in model.named_parameters():
            torch.testing.assert_close(
                param.grad, serial.get_parameter(name).grad, msg=name
            )


@reference_attention()
def _worker(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(82)
        model = build_test_gpt_oss(lora_adapters=[LoRAConfig(2), LoRAConfig(3)])
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.normal_(0, 0.03)
        serial = deepcopy(model)
        ids = torch.arange(1, 9)[None]
        labels = torch.stack((ids + 10, ids + 20), -1)
        labels[0, 1, 0] = -100
        weights = ids[..., None] * torch.tensor([0.5, 0.25])
        batch = Microbatch(
            ids,
            ids.ne(4),
            PackedDocuments.from_lengths((3, 5), "cpu"),
            torch.tensor([1, 0]),
            target_ids=labels,
            aux={"weights": weights},
        )

        def weighted_loss(logits: Tensor, chunk: dict) -> Tensor:
            targets = chunk["target_ids"]
            keep = chunk["score_mask"]
            token = chunk["input_ids"]
            assert torch.equal(keep, targets.ne(-100))
            assert torch.equal(chunk["target_mask"], keep & token[:, None].ne(4))
            slots = chunk["adapter_slots"]
            assert torch.equal(slots[token > 0], (token[token > 0] <= 3).long())
            scores = logits.log_softmax(-1).gather(1, targets.clamp_min(0))
            return -scores * chunk["aux"]["weights"]

        logits = torch.cat(
            [
                serial(row, adapter_slots=torch.full_like(row, slot))
                for row, slot in zip(ids.split((3, 5), 1), (1, 0), strict=True)
            ],
            1,
        )
        scores = logits.log_softmax(-1).gather(-1, labels.clamp_min(0))
        expected = -(weights * scores)[(labels != -100) & ids.ne(4)[..., None]].sum()
        expected.backward()
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2),
            ep_backend="torch",
            activation_checkpointing=ActivationCheckpointing.LAYER,
            head_chunk_size=3,
        )
        with Trainer(model, config, loss_reduction="sum") as trainer:
            metrics = trainer.forward_backward(batch, chunk_fn=weighted_loss)
            total = metrics["loss_sum"].clone()
            dist.all_reduce(total)
            torch.testing.assert_close(total, expected)
            # With beta1=0, Adam's first moment is the reduced gradient.
            trainer.optim_step(betas=(0.0, 0.999))
            sharded = expert_shards(model)
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                grad = serial.get_parameter(name).grad
                assert grad is not None
                if p in sharded:
                    grad = grad.chunk(2)[rank]
                torch.testing.assert_close(
                    trainer.optimizer.state[p]["exp_avg"],
                    grad,
                    atol=2e-6,
                    rtol=3e-5,
                    msg=name,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_chunk_loss_matches_serial_under_cp_ep_fsdp(tmp_path: Path) -> None:
    run_cpu_workers(_worker, tmp_path)


@reference_attention()
def test_chunk_callback_contract() -> None:
    batch = Microbatch(torch.arange(1, 6)[None])
    model = build_test_gpt_oss(lora_rank=2)

    def features(logits: Tensor, chunk: dict) -> Tensor:
        return logits[:, :2]

    with Trainer(model, TrainingConfig(head_chunk_size=0)) as trainer:
        with pytest.raises(ValueError, match="positive head_chunk_size"):
            trainer.forward(batch, chunk_fn=features)
    with Trainer(model, TrainingConfig(head_chunk_size=3)) as trainer:
        with pytest.raises(ValueError, match="one output row"):
            trainer.forward(batch, chunk_fn=lambda logits, _: logits.sum())
        with pytest.raises(ValueError, match="one loss per target"):
            trainer.forward_backward(batch, chunk_fn=features)
    with Trainer(
        model, TrainingConfig(head_chunk_size=3), forward_fn=lambda m, x: m(x)
    ) as trainer:
        with pytest.raises(ValueError, match="native Microbatch"):
            trainer.forward(batch, chunk_fn=features)
        with pytest.raises(ValueError, match="native Microbatch"):
            trainer.forward_backward(batch, chunk_fn=features)
