from __future__ import annotations

import math
from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import (
    Microbatch,
    _deterministic_training,
    _invariant_matmul,
    train_step,
)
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


def test_head_rejects_invalid_vocabulary_and_softcap() -> None:
    head = torch.nn.Linear(4, 8).requires_grad_(False)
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
    # Five predictions and one masked row per adapter. Each starts a fresh chunk.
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
        (phase, n) for n in (4, 2, 4, 2) for phase in ("forward", "backward")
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


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=80))]
)
def test_chunked_head_packed_adapter_matches_standalone(device: str) -> None:
    torch.manual_seed(441)
    width = 6144 if device == "cuda" else 64
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = torch.nn.Linear(width, 2176, bias=False, device=device, dtype=dtype)
    head = LoRALinear(
        base.requires_grad_(False), 8, num_adapters=3, slot_ranks=(8, 32, 16)
    )
    adapter = head.adapter_for_slot(1)
    torch.nn.init.normal_(adapter.lora_B.weight, std=0.03)
    # The prefix shifts chunk boundaries. Omitting the last masked prediction
    # would also turn the final two-row projection into a matrix-vector product.
    slots = torch.tensor([[0] * 43 + [1] * 258 + [2] * 17], device=device)
    ids = torch.randint(2176, slots.shape, device=device)
    states = torch.randn(*ids.shape, width, device=device, dtype=dtype)

    def evaluate(rows: slice) -> tuple[torch.Tensor, ...]:
        x = states[:, rows].clone().requires_grad_()
        labels, layout = ids[:, rows], slots[:, rows]
        route = AdapterRouting.from_tokens(layout, labels, 3)
        mask = layout[:, 1:] == layout[:, :-1]
        with use_adapter_routing(route):
            scores = chunked_target_logprobs(x, head, labels, 128)
            loss = chunked_target_logprobs(
                x, head, labels, 128, target_mask=mask, loss_scale=1.0
            )
        selected = scores[mask & (layout[:, 1:] == 1)]
        # Check both the immediate SFT adjoint and checkpointed score replay
        # after the model's routing context has exited.
        inputs = x, adapter.lora_A.weight, adapter.lora_B.weight
        results = [selected]
        for objective in (loss, -selected.sum()):
            dx, da, db = torch.autograd.grad(objective, inputs)
            results.extend((dx[layout == 1], da, db))
        return tuple(results)

    with _deterministic_training():
        packed = evaluate(slice(None))
        solo = evaluate(slice(43, 43 + 258))
    torch.testing.assert_close(packed, solo, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=80))]
)
def test_repeated_head_slot_keeps_gradients_separate_per_document(device: str) -> None:
    torch.manual_seed(134)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = torch.nn.Linear(512, 1024, bias=False, device=device, dtype=dtype)
    head = LoRALinear(base.requires_grad_(False), 7, num_adapters=2, slot_ranks=(7, 8))
    params = []
    for slot in range(2):
        f = head.adapter_for_slot(slot)
        torch.nn.init.normal_(f.lora_B.weight, std=0.03)
        params.append((f.lora_A.weight, f.lora_B.weight))

    # Both ranks have one-row tails, including the cuBLASLt 7 x 1 edge case.
    spans = ((0, 0, 129), (0, 129, 134), (1, 134, 263))
    ids = torch.randint(1024, (1, 263), device=device)
    slots = torch.zeros_like(ids)
    slots[:, 134:] = 1
    states = torch.randn(1, 263, 512, device=device, dtype=dtype)

    def evaluate(parts: tuple[tuple[int, int, int], ...]) -> list[torch.Tensor]:
        start, stop = parts[0][1], parts[-1][2]
        x = states[:, start:stop].clone().requires_grad_()
        labels = ids[:, start:stop]
        route = AdapterRouting.from_documents(
            slots[:, start:stop],
            tuple(hi - lo for _, lo, hi in parts),
            tuple(slot for slot, _, _ in parts),
        )
        with route.accumulate_documents(params) as docs, use_adapter_routing(docs):
            loss = chunked_target_logprobs(
                x, head, labels, 128, target_ids=labels, loss_scale=1.0
            )
            inputs = [
                docs.weights(i).get(p, p)
                for i, (slot, _, _) in enumerate(parts)
                for p in params[slot]
            ]
            return list(torch.autograd.grad(loss, inputs))

    with _invariant_matmul() if device == "cuda" else nullcontext():
        packed = evaluate(spans)
        solo = [grad for span in spans for grad in evaluate((span,))]
    torch.testing.assert_close(packed, solo, rtol=0, atol=0)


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
@pytest.mark.parametrize("lora", [False, True])
def test_head_preserves_tiny_confident_target_gradient(lora: bool) -> None:
    base = torch.nn.Linear(32, 2301, bias=False, device="cuda", dtype=torch.bfloat16)
    head = LoRALinear(base.requires_grad_(False), 8) if lora else base
    with torch.no_grad():
        base.weight[:, 0] = -100
        base.weight[0, 0] = 18
        base.weight[1, 0] = 0
        if isinstance(head, LoRALinear):
            head.lora_A.weight[0, 0] = 1
    x = torch.zeros(1, 1, 32, device="cuda", dtype=torch.bfloat16)
    x[..., 0] = 1
    ids = torch.zeros(1, 1, device="cuda", dtype=torch.long)
    loss = chunked_target_logprobs(x, head, ids, 1, target_ids=ids, loss_scale=1.0)
    loss.backward()
    assert loss.item() == pytest.approx(math.log1p(math.exp(-18)), rel=1e-5)
    grad = head.lora_B.weight.grad if isinstance(head, LoRALinear) else head.weight.grad
    assert grad is not None
    assert grad[0, 0].item() == pytest.approx(-1 / (1 + math.exp(18)), rel=0.004)


@pytest.mark.gpu
@pytest.mark.parametrize("softcap", [None, 2.0])
@pytest.mark.parametrize("trainable", [False, True])
def test_linear_head_matches_logprobs_and_nonuniform_adjoints(
    softcap: float | None,
    trainable: bool,
) -> None:
    torch.manual_seed(273)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    head = torch.nn.Linear(
        64, 2301, bias=True, device="cuda", dtype=dtype
    ).requires_grad_(trainable)
    vocab = 2301 if softcap is None else 2187
    ids = torch.randint(vocab, (2, 17), device="cuda")
    ids[:, 5] = -100
    x = torch.randn(2, 17, 64, dtype=dtype, device="cuda").requires_grad_()
    other = x.detach().clone().requires_grad_()
    upstream = torch.linspace(-1.5, 2.5, 32, device="cuda").reshape(2, 16)
    upstream[:, 1::3] = 0
    reference = deepcopy(head).float()
    logits = reference(x.float())[:, :-1, :vocab]
    if softcap is not None:
        logits = softcap * (logits / softcap).tanh()
    expected = -torch.nn.functional.cross_entropy(
        logits.mT, ids[:, 1:], reduction="none"
    )
    expected.backward(upstream)
    saved = []

    def save(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        actual = chunked_target_logprobs(
            other, head, ids, 7, vocab_size=vocab, softcap=softcap
        )
    assert all(vocab not in shape for shape in saved)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-6)
    actual.backward(upstream)
    assert other.grad is not None and x.grad is not None
    assert (other.grad[:, 4] == 0).all()
    assert (other.grad[:, :-1][:, 1::3] == 0).all()
    assert (other.grad[:, -1] == 0).all()
    relative = (other.grad.float() - x.grad.float()).norm() / x.grad.float().norm()
    assert relative.item() < 0.007
    for param, ref in zip(head.parameters(), reference.parameters(), strict=True):
        if trainable:
            assert param.grad is not None and ref.grad is not None
            assert not param.grad[vocab:].count_nonzero()
            assert (param.grad.float() - ref.grad).norm() < 0.01 * ref.grad.norm()
        else:
            assert param.grad is None
    with torch.no_grad():
        torch.testing.assert_close(
            chunked_target_logprobs(
                other, head, ids, 7, vocab_size=vocab, softcap=softcap
            ),
            expected,
            atol=2e-5,
            rtol=2e-6,
        )


@pytest.mark.gpu(sm_min=80)
def test_custom_head_preserves_forward_hooks_and_tiny_logprobs() -> None:
    head = torch.nn.Linear(32, 2, device="cuda", dtype=torch.bfloat16)
    x = torch.zeros(1, 1, 32, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(1, 1, device="cuda", dtype=torch.long)
    with head.register_forward_hook(
        lambda module, args, logits: logits.new_tensor([[18, 0]])
    ):
        scores = chunked_target_logprobs(x, head, ids, 1, target_ids=ids)
    assert scores.item() == pytest.approx(-math.log1p(math.exp(-18)), rel=1e-5)


@pytest.mark.gpu(sm_min=80)
def test_linear_head_candidate_and_sft_gradients() -> None:
    torch.manual_seed(191)
    head = torch.nn.Linear(64, 257, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 9, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(251, (2, 9), device="cuda", dtype=torch.int32)
    labels = torch.stack((ids, ids.roll(1, -1), ids), dim=-1)
    labels[:, 2, 1:] = -100
    mask = ids % 3 != 1
    inputs = (x, *head.parameters())
    logits = torch.nn.functional.linear(
        x.float(), head.weight.float(), head.bias.float()
    )
    expected = logits[..., :251].log_softmax(-1).gather(-1, labels.clamp_min(0).long())
    expected = expected.masked_fill(labels == -100, 0)
    scores = chunked_target_logprobs(x, head, ids, 5, target_ids=labels, vocab_size=251)
    torch.testing.assert_close(scores, expected, atol=2e-6, rtol=1e-6)
    upstream = torch.randn_like(scores)
    ref = torch.autograd.grad(expected, inputs, upstream, retain_graph=True)
    actual = torch.autograd.grad(scores, inputs, upstream)
    loss = chunked_target_logprobs(
        x,
        head,
        ids,
        5,
        target_ids=ids,
        target_mask=mask,
        loss_scale=0.125,
        vocab_size=251,
    )
    expected_loss = -expected[..., 0][mask].sum() * 0.125
    torch.testing.assert_close(loss, expected_loss)
    for grads, refs in (
        (actual, ref),
        (torch.autograd.grad(loss, inputs), torch.autograd.grad(expected_loss, inputs)),
    ):
        for g, r in zip(grads, refs, strict=True):
            assert (g.float() - r.float()).norm() < 0.01 * r.float().norm()
        assert not grads[1][251:].count_nonzero()
        assert not grads[2][251:].count_nonzero()
