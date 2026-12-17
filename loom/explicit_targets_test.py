"""Aligned targets and per-token data under packing, adapter grouping and CP."""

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
from loom.batch_order import order_adapter_microbatches
from loom.engine import PackedDocuments, prepare_microbatch
from loom.kernels.attention._testing import reference_attention
from loom.multimodal import ImageFeatures


def test_validate_aligned_fields_and_shift_implicit_labels() -> None:
    ids = torch.arange(6).reshape(2, 3)
    for bad in (ids.float(), ids[:, :-1], ids[..., None][..., :0]):
        with pytest.raises(ValueError, match="target_ids"):
            Microbatch(ids, target_ids=bad)
    with pytest.raises(ValueError, match="aux"):
        Microbatch(ids, aux={"weights": ids.flatten()})
    local = prepare_microbatch(
        Microbatch(ids, aux={"pairs": torch.stack([ids, ids], -1)}), None
    )
    torch.testing.assert_close(local["aux"]["pairs"][..., 0], local["target_ids"])
    with Trainer(build_test_gpt_oss(lora_rank=2)) as trainer:
        with pytest.raises(ValueError, match="vocabulary"):
            trainer.forward(Microbatch(ids, target_ids=ids - 1))


def test_explicit_labels_score_singletons_and_text_after_images() -> None:
    ids = torch.tensor([[1, 2, 10, 3]])
    image = ImageFeatures.from_tokens(ids[0, 1:], torch.randn(1, 4), image_token_id=10)
    batch = Microbatch(
        ids,
        packed=PackedDocuments.from_lengths((1, 3), "cpu"),
        images=(None, image),
        target_ids=torch.tensor([[4, -100, 3, -100]]),
    )
    local = prepare_microbatch(batch, None)
    assert local["target_mask"].tolist() == [[True, False, True, False]]
    torch.testing.assert_close(local["score_mask"], local["target_mask"])


def test_repacking_preserves_distinct_target_layouts() -> None:
    ids = torch.arange(6).view(2, 3)
    slots = torch.tensor([1, 0])
    batches = [
        Microbatch(ids, adapter_slots=slots),
        Microbatch(
            ids,
            adapter_slots=slots,
            target_ids=ids[..., None],
            aux={"pairs": ids[..., None]},
        ),
    ]
    ordered, indices = order_adapter_microbatches(batches)
    assert indices == [(1,), (3,), (0,), (2,)]
    for batch, (index,) in zip(ordered, indices, strict=True):
        assert (batch.target_ids is None) == (index < 2)
        if index >= 2:
            torch.testing.assert_close(batch.aux["pairs"], batch.target_ids)
            torch.testing.assert_close(batch.target_ids, ids[index % 2][None, :, None])


@pytest.mark.parametrize("chunk", [0, 2])
@pytest.mark.parametrize("multiple", [False, True])
@reference_attention()
def test_aligned_default_loss_matches_dense_gradients(
    chunk: int, multiple: bool
) -> None:
    torch.manual_seed(71)
    model = build_test_gpt_oss(lora_rank=2)
    reference = deepcopy(model)
    ids = torch.arange(8).reshape(2, 4)
    labels = ids + 12
    labels[0, 1] = -100
    mask = ids.ne(6)
    targets = torch.stack([labels, ids, ids], dim=-1) if multiple else labels
    batch = Microbatch(ids, mask, target_ids=targets)
    logits = reference(ids).log_softmax(-1)
    selected = logits.gather(
        -1, targets.clamp_min(0) if multiple else targets.clamp_min(0).unsqueeze(-1)
    )
    scores = selected.view_as(targets).masked_fill(targets == -100, 0)
    loss = -scores[mask].sum()
    loss.backward()
    with Trainer(model, TrainingConfig(head_chunk_size=chunk)) as trainer:
        if chunk:
            torch.testing.assert_close(trainer.forward(batch), scores)
        metrics = trainer.forward_backward(batch)
        torch.testing.assert_close(metrics["loss_sum"], loss)
        assert metrics["target_tokens"] == targets[mask].ne(-100).sum()
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)


@reference_attention()
def _packed_targets(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(91)
        model = build_test_gpt_oss(lora_adapters=[LoRAConfig(2), LoRAConfig(3)])
        ids = torch.arange(1, 9)[None]
        targets = torch.stack([ids + 10, ids + 20], -1)
        targets[0, 1, 0] = -100
        weights = ids.float().unsqueeze(-1) * torch.tensor([1.0, 2.0])
        # Slot 1 precedes slot 0. CP pads the widths from 3,5 to 4,8.
        batch = Microbatch(
            ids,
            ids.ne(4),
            PackedDocuments.from_lengths((3, 5), "cpu", real_lengths=(3, 4)),
            torch.tensor([1, 0]),
            target_ids=targets,
            aux={"weights": weights},
        )
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=2, cp=2), head_chunk_size=3
        )
        with Trainer(model, config) as trainer:

            def objective(scores: Tensor, local: dict) -> Tensor:
                valid = local["target_mask"]
                w = local["aux"]["weights"]
                token = local["input_ids"].float()
                torch.testing.assert_close(
                    w[..., 0][valid[..., 0]], token[valid[..., 0]]
                )
                torch.testing.assert_close(
                    w[..., 1][valid[..., 1]], 2 * token[valid[..., 1]]
                )
                assert (scores[~local["score_mask"]] == 0).all()
                return -(scores * w)[valid].sum()

            scores = trainer.forward(batch)
            expected = ([1, 0, 4, 5, 0, 0], [2, 3, 6, 7, 0, 0])[rank]
            assert scores.shape == (1, 6, 2)
            assert (scores[0, :, 1] != 0).tolist() == [bool(i) for i in expected]
            trainer.forward_backward(batch, objective)
            counts = trainer._counts.clone()
            dist.all_reduce(counts)
            assert counts.tolist() == [6, 5]
            assert trainer.optim_step().grad_norm > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_multi_target_adapter_order_and_padding(tmp_path: Path) -> None:
    run_cpu_workers(_packed_targets, tmp_path)
