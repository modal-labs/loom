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
from loom_miles.forward import miles_forward


@pytest.mark.parametrize(
    ("layout", "slots"),
    [("thd", (2, 0)), ("thd", None), ("bshd", (2, 0)), ("bshd", None)],
)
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
        tokens = torch.tensor([rows])
        positions = torch.cat([torch.arange(n) for n in (8, 12, 4)])
        miles_positions = positions.clone()
        miles_positions[5:8] = miles_positions[18:] = 0
        batch = dict(
            tokens=tokens,
            total_lengths=(5, 10),
            position_ids=miles_positions[tokens],
            cu_seqlens_host=(0, 8, 20, 24),
            cu_seqlens=torch.tensor([0, 8, 20, 24], dtype=torch.int32),
        )

        class Probe(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(
                self, ids: torch.Tensor, *, context_parallel: ContextShard
            ) -> torch.Tensor:
                cp = context_parallel
                assert cp.packed is not None and cp.packed.real_lengths == (5, 10, 0)
                assert cp.sequence_layout is ContextLayout.ZIGZAG
                torch.testing.assert_close(ids, tokens)
                torch.testing.assert_close(cp.position_ids, miles_positions[ids])
                self.hidden = ids.unsqueeze(-1) * self.scale
                self.hidden.retain_grad()
                with contiguous_context(cp) as layout:
                    local = layout.shard
                    assert local is not None
                    rows = layout.to_contiguous(ids)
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
        torch.testing.assert_close(output[..., 0], tokens.float() + owners[tokens])
        output.backward(output.detach())
        torch.testing.assert_close(model.hidden.grad, output)
    finally:
        dist.destroy_process_group()


def test_miles_contiguous_cp_roundtrip(tmp_path: Path) -> None:
    run_cpu_workers(_check_contiguous_cp, (tmp_path / "init").as_uri())
