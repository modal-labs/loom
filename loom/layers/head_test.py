from __future__ import annotations

import math
from copy import deepcopy

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import Microbatch, train_step
from loom.layers import LoRALinear
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.head import chunked_target_logprobs


def test_chunked_candidate_scores_and_gradients_match_full_projection() -> None:
    # Custom eager heads need not expose out_features.
    head = torch.nn.Sequential(torch.nn.Linear(8, 17))
    x = torch.randn(2, 5, 8, requires_grad=True)
    ids = torch.arange(10).view(2, 5)
    labels = torch.stack((ids, ids, ids + 1), dim=-1)
    labels[1, 1, 2] = -100
    values = chunked_target_logprobs(x, head, ids, 3, target_ids=labels)
    full = head(x).log_softmax(-1).gather(-1, labels.clamp_min(0))
    expected = full.masked_fill(labels == -100, 0)
    torch.testing.assert_close(values, expected)
    upstream = torch.randn_like(values)
    inputs = (x, *head.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(values, inputs, upstream),
        torch.autograd.grad(expected, inputs, upstream),
    )


@pytest.mark.parametrize("backend", ["eager", "combined", "fused"])
def test_head_rejects_invalid_vocabulary_and_softcap(backend: str) -> None:
    if backend == "fused":
        pytest.importorskip("triton")
    head = torch.nn.Linear(4, 8).requires_grad_(False)
    setattr(head, "loom_head_backend", backend)
    x = torch.randn(1, 2, 4)
    ids = torch.tensor([[0, 8]])
    for vocab in (0, 9):
        with pytest.raises(ValueError, match="vocab_size"):
            chunked_target_logprobs(x, head, ids, 2, vocab_size=vocab)
    for cap in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="softcap"):
            chunked_target_logprobs(x, head, ids, 2, softcap=cap)


def test_sft_backpropagates_each_head_chunk_before_the_next_projection() -> None:
    torch.manual_seed(107)
    model = build_test_gpt_oss(
        lora_adapters=[{"rank": r, "train_mlp": False} for r in (2, 3, 4)]
    )
    # Both head paths must exclude checkpoint padding even without softcapping.
    model.vocab_size -= 3
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lora_B.weight"):
                param.normal_(std=0.03)
    reference = deepcopy(model)
    # Five predictions per document. The middle chunk spans both active adapters.
    ids = torch.arange(1, 13).view(2, 6)
    batch = Microbatch(ids, loss_mask=ids % 3 != 0, adapter_slots=torch.tensor([0, 1]))
    expected = train_step(
        reference,
        torch.optim.SGD(reference.parameters(), lr=0.1),
        [batch],
        head_chunk_size=0,
    )
    events = []

    def observe(
        module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], logits: torch.Tensor
    ) -> None:
        events.append(("forward", logits.size(0)))
        logits.register_hook(lambda grad: events.append(("backward", grad.size(0))))

    with model.lm_head.register_forward_hook(observe):
        actual = train_step(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            [batch],
            head_chunk_size=4,
        )
    assert events == [
        (phase, n) for n in (4, 4, 2) for phase in ("forward", "backward")
    ]
    assert actual.target_tokens == expected.target_tokens == 6
    assert actual.loss == pytest.approx(expected.loss, rel=1e-6)
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert (param.grad is None) == (".extra_adapters.1." in name)
            torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)


@pytest.mark.gpu(sm_min=80)
@pytest.mark.parametrize(
    "vocab_size,softcap", [(2301, None), (2187, 2.0), (2176, None)]
)
def test_combined_head_mixed_adapters_and_updated_weights(
    vocab_size: int,
    softcap: float | None,
) -> None:
    torch.manual_seed(610)
    base = torch.nn.Linear(64, 2301, bias=False, device="cuda", dtype=torch.bfloat16)
    head = LoRALinear(
        base.requires_grad_(False), 16, num_adapters=5, slot_ranks=(16, 16, 0, 8, 4)
    )
    head.loom_head_backend = "combined"
    # Reuse the packed base for slots 0 and 1, then handle an omitted head
    # and a rank change. Slot 4 remains idle.
    slots = torch.tensor([[0] * 7 + [1] * 4 + [2] * 2 + [3] * 4], device="cuda")
    ids = torch.randint(vocab_size, slots.shape, device="cuda")
    route = AdapterRouting.from_tokens(slots, ids, head.num_adapters)
    mask = torch.arange(ids.numel(), device="cuda").view_as(ids) % 3 != 1
    x = torch.randn(
        *ids.shape, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    inputs = (x, *(p for p in head.parameters() if p.requires_grad))
    scale = 0.125
    for _ in range(2):
        with torch.no_grad():
            parts = []
            for slot, start, stop in route.spans:
                adapter = head.adapter_for_slot(slot)
                rows = x[0, start:stop]
                scores = rows.double() @ base.weight.double().T
                if adapter.lora_A.out_features:
                    adapter.lora_B.weight.normal_(std=0.1)
                    z = rows @ adapter.lora_A.weight.bfloat16().T
                    scores += z.double() @ adapter.lora_B.weight.bfloat16().double().T
                parts.append(scores)
        raw = torch.cat(parts).float().requires_grad_()
        logits = raw[:, :vocab_size]
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        expected = (
            torch.nn.functional.cross_entropy(
                logits.double(), ids.masked_fill(~mask, -100).flatten(), reduction="sum"
            )
            * scale
        )
        (dlogits,) = torch.autograd.grad(expected, raw)
        candidates = torch.stack([ids, ids.roll(1, -1)], dim=-1)
        with use_adapter_routing(route):
            selected = chunked_target_logprobs(
                x,
                head,
                ids,
                5,
                target_ids=candidates,
                vocab_size=vocab_size,
                softcap=softcap,
            )
        expected_scores = logits.log_softmax(-1).unsqueeze(0).gather(-1, candidates)
        torch.testing.assert_close(selected, expected_scores, atol=2e-6, rtol=1e-6)
        selected_dx = torch.autograd.grad(-selected[mask][:, 0].sum() * scale, x)[0]
        with use_adapter_routing(route):
            # Apply the reference adjoint through the independent, unfused projections.
            ref = torch.autograd.grad(
                head(x), inputs, dlogits.bfloat16().unsqueeze(0), allow_unused=True
            )
            actual = chunked_target_logprobs(
                x,
                head,
                ids,
                5,
                target_ids=ids,
                target_mask=mask,
                loss_scale=scale,
                vocab_size=vocab_size,
                softcap=softcap,
            )
        torch.testing.assert_close(actual, expected.float(), atol=2e-6, rtol=1e-6)
        grads = torch.autograd.grad(actual, inputs, allow_unused=True)
        torch.testing.assert_close(selected_dx, grads[0])
        assert grads[-2:] == (None, None)
        assert (grads[0][~mask] == 0).all()
        for g, r in zip(grads, ref, strict=True):
            if r is None:
                assert g is None
            else:
                assert g.dtype == r.dtype
                if g.size(0) == base.out_features:
                    assert not g[vocab_size:].count_nonzero()
                # Chunked BF16 products accumulate into FP32 adapter gradients.
                assert (g.float() - r.float()).norm() < 0.01 * r.float().norm()


@pytest.mark.gpu(sm_min=80)
def test_aligned_head_adjoint_clears_invalid_columns() -> None:
    from loom.kernels.logprobs import _adjoint, _logprobs

    # Six padding columns after a partial vocabulary tile. A masked -inf logit
    # would give 0 * inf in the softcap derivative without explicit zeroing.
    raw = torch.randn(3, 4104, device="cuda")
    raw[:, 4098:] = torch.nan
    ids = torch.tensor([[4097, 4097], [0, 3], [-100, -100]], device="cuda")
    for labels in (ids[:, :1].contiguous(), ids):
        logits = raw.clone()[:, :4098]
        out = logits.new_empty(labels.shape)
        stats = _logprobs(logits, labels, out, softcap=2.0)
        grad = torch.full_like(raw, torch.nan, dtype=torch.bfloat16)
        _adjoint(logits, labels, stats, torch.ones_like(out), grad, softcap=2.0)
        assert torch.isfinite(out).all()
        assert torch.isfinite(grad).all()
        assert not grad[:, 4098:].count_nonzero()


@pytest.mark.gpu(sm_min=80)
def test_combined_head_preserves_tiny_confident_target_gradient() -> None:
    base = torch.nn.Linear(32, 2301, bias=False, device="cuda", dtype=torch.bfloat16)
    head = LoRALinear(base.requires_grad_(False), 8)
    head.loom_head_backend = "combined"
    with torch.no_grad():
        base.weight[:, 0] = -100
        base.weight[0, 0] = 18
        base.weight[1, 0] = 0
        head.lora_A.weight[0, 0] = 1
    x = torch.zeros(1, 1, 32, device="cuda", dtype=torch.bfloat16)
    x[..., 0] = 1
    ids = torch.zeros(1, 1, device="cuda", dtype=torch.long)
    loss = chunked_target_logprobs(x, head, ids, 1, target_ids=ids, loss_scale=1.0)
    loss.backward()
    assert loss.item() == pytest.approx(math.log1p(math.exp(-18)), rel=1e-5)
    assert head.lora_B.weight.grad is not None
    assert head.lora_B.weight.grad[0, 0].item() == pytest.approx(
        -1 / (1 + math.exp(18)), rel=0.004
    )


@pytest.mark.gpu
@pytest.mark.parametrize("softcap", [None, 2.0])
def test_frozen_head_matches_logprobs_and_nonuniform_adjoints(
    softcap: float | None,
) -> None:
    torch.manual_seed(273)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    head = torch.nn.Linear(
        64, 2301, bias=True, device="cuda", dtype=dtype
    ).requires_grad_(False)
    vocab = 2301 if softcap is None else 2187
    ids = torch.randint(vocab, (2, 17), device="cuda")
    ids[:, 5] = -100
    x = torch.randn(2, 17, 64, dtype=dtype, device="cuda").requires_grad_()
    other = x.detach().clone().requires_grad_()
    upstream = torch.linspace(-1.5, 2.5, 32, device="cuda").reshape(2, 16)
    upstream[:, 1::3] = 0
    if softcap is None:
        expected = chunked_target_logprobs(x, head, ids, 7)
    else:
        logits = torch.nn.functional.linear(
            x.float(), head.weight.float(), head.bias.float()
        )
        logits = softcap * (logits[:, :-1, :vocab] / softcap).tanh()
        expected = -torch.nn.functional.cross_entropy(
            logits.mT, ids[:, 1:], reduction="none"
        )
    expected.backward(upstream)
    setattr(head, "loom_head_backend", "fused")
    saved = []

    def save(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        actual = chunked_target_logprobs(
            other, head, ids, 7, vocab_size=vocab, softcap=softcap
        )
    assert saved == [(32, 64)]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-6)
    actual.backward(upstream)
    assert other.grad is not None and x.grad is not None
    assert (other.grad[:, 4] == 0).all()
    assert (other.grad[:, :-1][:, 1::3] == 0).all()
    assert (other.grad[:, -1] == 0).all()
    relative = (other.grad.float() - x.grad.float()).norm() / x.grad.float().norm()
    assert relative.item() < 0.007
    with torch.no_grad():
        torch.testing.assert_close(
            chunked_target_logprobs(
                other, head, ids, 7, vocab_size=vocab, softcap=softcap
            ),
            expected,
            atol=2e-5,
            rtol=2e-6,
        )


def test_fused_classifier_rejects_trainable_weights() -> None:
    pytest.importorskip("triton")
    head = torch.nn.Linear(4, 10)
    setattr(head, "loom_head_backend", "fused")
    with pytest.raises(ValueError, match="frozen linear classifier"):
        chunked_target_logprobs(
            torch.zeros(1, 3, 4), head, torch.ones(1, 3, dtype=torch.long), 2
        )
