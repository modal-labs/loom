from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.kernels.attention._testing import reference_attention
from loom.layers.context import contiguous_context
from loom.parallelism import ContextLayout, ContextShard
from loom.train import (
    ActivationCheckpointing,
    LossReduction,
    Trainer,
    TrainingConfig,
)
from loom_miles.forward import miles_microbatch


def miles_forward(
    model: torch.nn.Module, batch: dict, *, cp_group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    # Keep gradients live for comparison to a serial per-document reference.
    inputs = miles_microbatch(model, batch, cp=cp_group.size() if cp_group else 1)
    return Trainer._from_prepared(model, None, context_group=cp_group)._score(inputs)


@pytest.mark.parametrize("layout", ["thd", "bshd"])
@pytest.mark.parametrize("slots", [(2, 0), (0, 2), None])
@reference_attention()
def test_miles_response_logits_and_gradients_match_independent_documents(
    layout: str,
    slots: tuple[int, int] | None,
) -> None:
    torch.manual_seed(17)
    model = build_test_gpt_oss(lora_rank=2, num_adapters=3 if slots else 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.05)
    reference = deepcopy(model)
    docs = [torch.tensor([3, 4, 5, 6]), torch.tensor([7, 8])]
    batch: dict = {
        "total_lengths": [4, 2],
        "response_lengths": [2, 1],
        "loss_masks": [torch.tensor([1, 0]), torch.tensor([1])],
        "unconcat_tokens": docs,
    }
    if slots is not None:
        batch["adapter_slots"] = slots
    if layout == "thd":
        batch.update(
            tokens=torch.tensor([[3, 4, 5, 6, 7, 8, 0, 0]]),
            position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 0, 0]]),
            cu_seqlens_host=(0, 4, 6, 8),
            cu_seqlens=torch.tensor([0, 4, 6, 8], dtype=torch.int32),
        )
    else:
        batch.update(
            tokens=torch.tensor([[3, 4, 5, 6], [7, 8, 0, 0]]),
            position_ids=torch.tensor([[0, 1, 2, 3], [0, 1, 0, 0]]),
            max_seq_lens=[4, 4],
        )

    logits = miles_forward(model, batch)
    assert logits.shape == (*batch["tokens"].shape, model.vocab_size)
    if layout == "thd":
        actual = [logits[0, :4], logits[0, 4:6]]
        # The alignment tail is fully masked by Miles.
    else:
        actual = [logits[0, :4], logits[1, :2]]
    expected = [
        reference(doc[None], adapter_slots=torch.full_like(doc[None], slots[i]))[0]
        if slots
        else reference(doc[None])[0]
        for i, doc in enumerate(docs)
    ]

    def response_loss(logit_rows: Sequence[torch.Tensor]) -> torch.Tensor:
        loss = logit_rows[0].new_zeros(())
        for scores, doc, length, mask in zip(
            logit_rows,
            docs,
            batch["response_lengths"],
            batch["loss_masks"],
            strict=True,
        ):
            response_scores = scores[-length - 1 : -1].log_softmax(-1)
            logprobs = response_scores.gather(-1, doc[-length:, None]).squeeze(-1)
            loss = loss - (logprobs * mask).sum()
        return loss

    torch.testing.assert_close(actual, expected)
    response_loss(actual).backward()
    response_loss(expected).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, reference.get_parameter(name).grad)
        if slots and ".extra_adapters.0." in name:
            assert p.grad is None


def test_sharded_or_ambiguous_miles_pack_rejected() -> None:
    model = build_test_gpt_oss()
    batch = {"tokens": torch.tensor([[3, 4, 5]]), "total_lengths": [4, 2]}
    with pytest.raises(ValueError, match="CP=1"):
        miles_forward(model, batch)
    batch["cu_seqlens_host"] = (0, 4, 6)
    with pytest.raises(ValueError, match="CP=1"):
        miles_forward(model, batch)


def test_miles_multi_lora_requires_valid_document_slots() -> None:
    policy = build_test_gpt_oss(lora_rank=2, num_adapters=3)
    batch = dict(
        tokens=torch.tensor([[1, 2], [3, 4]]), total_lengths=[2, 2], max_seq_lens=[2, 2]
    )
    for slots in (None, [0], [-1, 0], [0, 3], [0.0, 1.0]):
        with pytest.raises(ValueError, match="adapter_slots"):
            miles_forward(policy, dict(batch, adapter_slots=slots))


@pytest.mark.gpu(sm=(90, 100, 103))
def test_miles_packed_scores_match_across_batches_and_recomputation() -> None:
    from loom.models._testing_batch_invariance import make_model

    device = torch.device("cuda", 0)
    model = make_model("qwen3", device)
    config = TrainingConfig(activation_checkpointing=ActivationCheckpointing.LAYER)
    target = torch.arange(113, device=device)

    def batch(n: int) -> dict:
        tokens = torch.cat((torch.arange(n, device=device) % 1024, target))
        return dict(
            tokens=tokens[None],
            total_lengths=[n, len(target)],
            cu_seqlens_host=(0, n, len(tokens)),
            adapter_slots=[0, 1],
        )

    calls = 0

    def check_matmul(*_: object) -> None:
        nonlocal calls
        calls += 1
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k

    with (
        Trainer(model, config, loss_reduction=LossReduction.RANK_MEAN) as trainer,
        model.get_submodule("model.layers.0").register_forward_pre_hook(check_matmul),
    ):
        expected = trainer.forward(miles_microbatch(model, batch(19)))[
            :, -len(target) :
        ]

        def loss(logits: torch.Tensor, _: dict) -> torch.Tensor:
            actual = logits[:, -len(target) :]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            return actual.float().square().mean()

        trainer.forward_backward(miles_microbatch(model, batch(2049)), loss_fn=loss)
        assert calls == 3  # Scoring, training and activation recomputation.


@reference_attention()
def _check_contiguous_cp(rank: int, init: str) -> None:
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        assert group is not None
        # Two padded documents and a separate alignment tail. Token IDs are
        # physical offsets, so each direction of the permutation can be checked.
        rows = (
            [0, 1, 6, 7, 8, 9, 10, 17, 18, 19, 20, 23],
            [2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 21, 22],
        )[rank]
        columns = torch.tensor([rows])
        keep = (columns < 5) | ((columns >= 8) & (columns < 18))
        tokens = columns.masked_fill(~keep, 0)
        docs = [torch.arange(5), torch.arange(8, 18)]
        positions = torch.cat([torch.arange(n) for n in (8, 12, 4)])
        positions[5:8] = 4
        positions[18:20] = 9
        batch = dict(
            tokens=tokens,
            unconcat_tokens=docs,
            total_lengths=(5, 10),
            position_ids=positions[columns].masked_fill(~keep, 0),
            cu_seqlens_host=(0, 8, 20, 24),
            cu_seqlens=torch.tensor([0, 8, 20, 24], dtype=torch.int32),
            adapter_slots=[0, 2],
            adapter_token_counts=torch.tensor([4, 0, 8]),
        )

        class Probe(torch.nn.Module):
            num_adapters = 3
            lora_adapters = (object(), None, object())

            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(
                self,
                ids: torch.Tensor,
                *,
                context_parallel: ContextShard,
                adapter_slots: torch.Tensor,
            ) -> torch.Tensor:
                assert adapter_slots.flatten().tolist() == [0] * 4 + [2] * 8
                cp = context_parallel
                assert cp.packed is not None and cp.packed.real_lengths == (5, 10, 0)
                assert cp.sequence_layout is ContextLayout.ZIGZAG
                torch.testing.assert_close(ids, tokens)
                torch.testing.assert_close(cp.position_ids, positions[columns])
                self.hidden = ids.unsqueeze(-1) * self.scale
                self.hidden.retain_grad()
                layout = contiguous_context(cp)
                local = layout.shard
                assert local is not None
                rows = layout.to_contiguous(columns)
                expected = torch.tensor(
                    (
                        [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 20, 21],
                        [4, 5, 6, 7, 14, 15, 16, 17, 18, 19, 22, 23],
                    )[rank]
                )
                torch.testing.assert_close(rows[0], expected)
                torch.testing.assert_close(local.position_ids, positions[rows])
                ordered = layout.to_contiguous(self.hidden)
                return layout.restore(ordered + rank)

        model = Probe()
        output = miles_forward(model, batch, cp_group=group)
        owners = torch.tensor([0] * 4 + [1] * 4 + [0] * 6 + [1] * 6 + [0] * 2 + [1] * 2)
        torch.testing.assert_close(output[..., 0], tokens.float() + owners[columns])
        output.backward(output.detach())
        torch.testing.assert_close(model.hidden.grad, output)

        # Each rank sees four rows from slot 0 and six from slot 2, plus the
        # masked tail. Replay the checkpointed decoder after the forward exits.
        torch.manual_seed(17)
        policy = build_test_gpt_oss(lora_rank=2, num_adapters=3)
        with torch.no_grad():
            for p in policy.parameters():
                if p.requires_grad:
                    p.normal_(std=0.05)
        reference = deepcopy(policy)
        policy.checkpointing = ActivationCheckpointing.LAYER
        actual = miles_forward(policy, batch, cp_group=group)
        expected = torch.cat(
            [
                reference(doc[None], adapter_slots=torch.full_like(doc[None], slot))[0]
                for doc, slot in zip(docs, (0, 2), strict=True)
            ]
        )
        selected = tokens[keep]
        indices = torch.where(selected < 5, selected, selected - 3)
        torch.testing.assert_close(actual[keep], expected[indices])
        actual[keep].square().sum().backward()
        expected.square().sum().backward()
        for name, p in policy.named_parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
            torch.testing.assert_close(
                p.grad, reference.get_parameter(name).grad, msg=name
            )
        # The frozen reference receives Miles' same batch without policy routing.
        frozen = build_test_gpt_oss().requires_grad_(False)
        torch.testing.assert_close(
            miles_forward(frozen, batch, cp_group=group),
            miles_forward(frozen, dict(batch, adapter_slots=None), cp_group=group),
        )
        with pytest.raises(ValueError, match="sorted"):
            miles_forward(policy, dict(batch, adapter_slots=[2, 0]), cp_group=group)
    finally:
        dist.destroy_process_group()


def test_miles_contiguous_cp_roundtrip(tmp_path: Path) -> None:
    run_cpu_workers(_check_contiguous_cp, (tmp_path / "init").as_uri())
