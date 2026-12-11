from copy import deepcopy

import pytest
import torch

from loom.miles import miles_forward
from loom.models import build_model


@pytest.mark.parametrize("layout", ["thd", "bshd"])
def test_miles_response_logits_and_gradients_match_independent_documents(layout):
    torch.manual_seed(17)
    model = build_model("tiny-dense", lora_rank=2)
    reference = deepcopy(model)
    docs = [torch.tensor([3, 4, 5, 6]), torch.tensor([7, 8])]
    batch = {
        "total_lengths": [4, 2],
        "response_lengths": [2, 1],
        "loss_masks": [torch.tensor([1, 0]), torch.tensor([1])],
        "unconcat_tokens": docs,
    }
    if layout == "thd":
        batch.update(
            tokens=torch.tensor([[3, 4, 5, 6, 7, 8, 0, 0]]),
            position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 0, 0]]),
            cu_seqlens_host=(0, 4, 6, 8),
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
        assert logits[0, 6:].count_nonzero() == 0
    else:
        actual = [logits[0, :4], logits[1, :2]]
    expected = [reference(doc.unsqueeze(0))[0] for doc in docs]

    def response_loss(logit_rows):
        loss = 0
        for scores, doc, length, mask in zip(
            logit_rows, docs, batch["response_lengths"], batch["loss_masks"], strict=True
        ):
            response_scores = scores[-length - 1 : -1].log_softmax(-1)
            logprobs = response_scores.gather(-1, doc[-length:, None]).squeeze(-1)
            loss = loss - (logprobs * mask).sum()
        return loss

    torch.testing.assert_close(actual, expected)
    response_loss(actual).backward()
    response_loss(expected).backward()
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


def test_sharded_or_ambiguous_miles_pack_rejected():
    model = build_model("tiny-dense")
    batch = {"tokens": torch.tensor([[3, 4, 5]]), "total_lengths": [4, 2]}
    with pytest.raises(ValueError, match="CP=1"):
        miles_forward(model, batch)
    batch["cu_seqlens_host"] = (0, 4, 6)
    with pytest.raises(ValueError, match="CP=1"):
        miles_forward(model, batch)
