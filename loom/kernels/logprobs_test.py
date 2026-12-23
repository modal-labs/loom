from __future__ import annotations

import pytest
import torch

from loom import IGNORE_INDEX

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(("index_dtype", "k"), [(torch.int64, 1), (torch.int32, 3)])
def test_logprobs_extract(index_dtype: torch.dtype, k: int) -> None:
    from loom import logprobs_extract

    torch.manual_seed(45)
    x = torch.randn(4, 8749, device="cuda", dtype=torch.float32)
    x[0].fill_(-100)
    x[0, 0], x[0, -1] = 0, 18
    x[1, 1] = x[1, -1] = 10
    ids = torch.tensor(
        [
            [8748, 8748, IGNORE_INDEX],
            [1, 8748, 1],
            [13, 0, IGNORE_INDEX],
            [IGNORE_INDEX] * 3,
        ],
        device="cuda",
        dtype=index_dtype,
    )[:, :k]
    values = logprobs_extract(x.requires_grad_(), ids)
    ref = x.detach().double().requires_grad_()
    columns = ids.long().clamp_min(0)
    expected = (
        ref.log_softmax(-1).gather(1, columns).masked_fill(ids == IGNORE_INDEX, 0)
    )
    weights = torch.linspace(2, -1, ids.numel(), device="cuda").view_as(ids)
    (dx,) = torch.autograd.grad(values, x, weights)
    (grad,) = torch.autograd.grad(expected, ref, weights.double())
    # A larger absolute tolerance would accept zero loss and gradient at margin 18.
    torch.testing.assert_close(values, expected.float(), atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(dx, grad.float(), atol=1e-12, rtol=1e-5)
    if k == 1:
        scores = logprobs_extract(x, ids[:, 0])
        (g,) = torch.autograd.grad(scores, x, weights[:, 0])
        assert torch.equal(scores.view(torch.int32), values[:, 0].view(torch.int32))
        assert torch.equal(g.view(torch.int32), dx.view(torch.int32))
    # Changing the batch size must leave each row's reduction tree unchanged.
    for part in (slice(0, 1), slice(1, 4)):
        rows = x[part]
        scores = logprobs_extract(rows, ids[part])
        (g,) = torch.autograd.grad(scores, rows, weights[part])
        assert torch.equal(scores.view(torch.int32), values[part].view(torch.int32))
        assert torch.equal(g.view(torch.int32), dx[part].view(torch.int32))


def test_logprobs_extract_validates_inputs() -> None:
    from loom import logprobs_extract

    x = torch.zeros(3, 8, device="cuda", dtype=torch.float32)
    ids = torch.zeros(3, 1, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError, match="FP32"):
        logprobs_extract(x.bfloat16(), ids)
    with pytest.raises(ValueError, match="target_tokens"):
        logprobs_extract(x, ids[:, None])
    assert logprobs_extract(x[:0], ids[:0, 0]).shape == (0,)


@pytest.mark.parametrize("k", [32, 257, 1024, 4096])
def test_repeated_candidates(k: int) -> None:
    from loom import logprobs_extract

    torch.manual_seed(49)
    x = torch.randn(5, 8200, device="cuda")[:, :8197]
    ids = torch.randint(0, 128, (5, k), device=x.device)
    ids[:, ::7] = IGNORE_INDEX
    ids[0].fill_(IGNORE_INDEX)
    ids[1, 1:] = 9
    # Tiny weights on both sides of a dominant, repeated ID must survive.
    x[2].fill_(-100)
    x[2, 0] = 0
    x[2, 10] = 18
    ids[2].fill_(IGNORE_INDEX)
    ids[2, :4] = ids.new_tensor([10, 11, 9, 10])
    x[3, 1] = x[3, 10] = 10
    weights = torch.randint(-8, 9, ids.shape, device=x.device).float() / 16
    weights[1].uniform_()
    weights[2, :4] = weights.new_tensor([0.5, 1e-9, 2e-9, 0.5])

    ref = x.double().requires_grad_()
    expected = (
        ref.log_softmax(-1)
        .gather(1, ids.clamp_min(0))
        .masked_fill(ids == IGNORE_INDEX, 0)
    )
    (grad,) = torch.autograd.grad(expected, ref, weights.double())

    def run(
        rows: torch.Tensor, targets: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = logprobs_extract(rows.requires_grad_(), targets)
        (dx,) = torch.autograd.grad(scores, rows, w)
        return scores, dx

    scores, dx = run(x, ids, weights)
    torch.testing.assert_close(scores, expected.float(), rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(dx, grad.float(), rtol=1e-5, atol=1e-12)
    first = logprobs_extract(x, ids[:, 1:2])
    assert torch.equal(scores[:, 1:2].view(torch.int32), first.view(torch.int32))
    for part in (slice(None), slice(1, 4)):
        replay, replay_grad = run(x[part], ids[part], weights[part])
        assert torch.equal(scores[part].view(torch.int32), replay.view(torch.int32))
        assert torch.equal(dx[part].view(torch.int32), replay_grad.view(torch.int32))


def test_padded_head_candidate_gradients() -> None:
    from loom.kernels.logprobs import _adjoint, _logprobs

    torch.manual_seed(17)
    logits = torch.randn(3, 4104, device="cuda")[:, :4099]
    ref = logits.double().requires_grad_()
    ids = torch.randint(0, 4099, (3, 333), device=logits.device, dtype=torch.int32)
    ids[:, 1::3] = 2
    ids[:, ::7] = IGNORE_INDEX
    weights = torch.randn_like(ids, dtype=torch.float32)
    scores = torch.empty_like(weights)
    dx = torch.empty(3, 4104, device=logits.device, dtype=torch.float16)
    stats = _logprobs(logits, ids, scores, softcap=3.0, logit_scale=0.5)
    _adjoint(logits, ids, stats, weights, dx, softcap=3.0, logit_scale=0.5)

    scaled = 3.0 * torch.tanh(ref * 0.5 / 3.0)
    expected = (
        scaled.log_softmax(-1)
        .gather(1, ids.long().clamp_min(0))
        .masked_fill(ids == IGNORE_INDEX, 0)
    )
    (grad,) = torch.autograd.grad(expected, ref, weights.double())
    torch.testing.assert_close(scores, expected.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(dx[:, :4099].float(), grad.float(), rtol=1e-3, atol=1e-6)
    assert not dx[:, 4099:].count_nonzero()


@pytest.mark.parametrize(
    "vocab,softcap,scale",
    [(4099, None, 1.0), (4100, None, 1.0), (200058, 30.0, 1.0), (200058, None, 0.238)],
)
def test_padded_head_scores_match_compact(
    vocab: int, softcap: float | None, scale: float
) -> None:
    from loom.kernels.logprobs import _logprobs, logprobs_extract
    from loom.layers.head import finalize_logits

    # Inkling's 200,058 logits occupy 200,064 floats in the fused head.
    torch.manual_seed(557)
    padded = torch.randn(64, vocab + (-vocab % 8), device="cuda")[:, :vocab]
    padded.mul_(5)
    labels = padded.argmax(1)
    compact = finalize_logits(padded.contiguous(), vocab, softcap, scale)
    expected = logprobs_extract(compact, labels)
    scores = torch.empty_like(expected)
    _logprobs(padded, labels[:, None], scores, softcap=softcap, logit_scale=scale)
    assert torch.equal(padded, compact)
    assert torch.equal(scores.view(torch.int32), expected.view(torch.int32))
    # Slicing off one row can also change the base pointer's alignment.
    sliced = logprobs_extract(compact[1:], labels[1:])
    assert torch.equal(sliced.view(torch.int32), expected[1:].view(torch.int32))
