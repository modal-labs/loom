from __future__ import annotations

import math
from copy import copy, deepcopy

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import Microbatch, _deterministic_training, train_step
from loom.layers import Linear, LoRALinear
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.head import chunked_target_logprobs, finalize_logits


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fp32_logits_preserve_accumulator_and_gradients(device: str) -> None:
    torch.manual_seed(731)
    dtype = (
        torch.bfloat16
        if device == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    head = Linear(64, 257, device=device, dtype=dtype, fp32_output=True)
    x = torch.randn(2, 7, 64, device=device, dtype=dtype, requires_grad=True)
    vocab = 251
    expected = torch.nn.functional.linear(
        x.float(), head.weight.float(), head.bias.float()
    )[..., :vocab]
    actual = finalize_logits(head(x), vocab, None)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
    rounded = torch.nn.functional.linear(x, head.weight, head.bias)[..., :vocab]
    assert not torch.equal(actual, rounded.float())
    inputs = (x, *head.parameters())
    upstream = torch.randn(2, vocab, 7, device=device).mT
    reference = torch.autograd.grad(expected, inputs, upstream)
    grads = torch.autograd.grad(actual, inputs, upstream)
    for grad, ref in zip(grads, reference, strict=True):
        assert (grad.float() - ref.float()).norm() < 0.01 * ref.float().norm()
    assert not grads[1][vocab:].count_nonzero()
    assert not grads[2][vocab:].count_nonzero()


def test_fp32_head_keeps_precision_with_adapters_and_hooks() -> None:
    torch.manual_seed(731)
    base = Linear(16, 23, bias=False, dtype=torch.bfloat16, fp32_output=True)
    head = LoRALinear(base.requires_grad_(False), 4, num_adapters=2)
    x = torch.randn(1, 6, 16, dtype=torch.bfloat16)
    ids = torch.arange(6).view(1, -1)
    route = AdapterRouting.from_tokens(ids // 3, ids, 2)
    for slot in range(2):
        torch.nn.init.normal_(head.adapter_for_slot(slot).lora_B.weight)
    expected = base(x)
    for slot, start, stop in route.spans:
        adapter = head.adapter_for_slot(slot)
        expected[:, start:stop] += adapter.lora_B(
            adapter.lora_A(x[:, start:stop].float())
        )

    calls = []
    with (
        use_adapter_routing(route),
        torch.autocast("cpu", dtype=torch.bfloat16),
        head.register_forward_hook(lambda _, args, out: calls.append(out.dtype)),
    ):
        logits = head(x)
        scores = chunked_target_logprobs(x, head, ids, 4, target_ids=ids)
    assert calls == [torch.float32] * 3
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(
        scores, expected.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
    )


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
    base = Linear(
        64, 2301, bias=False, device="cuda", dtype=torch.bfloat16, fp32_output=True
    )
    head = LoRALinear(
        base.requires_grad_(False), 16, num_adapters=5, slot_ranks=(16, 16, 0, 8, 4)
    )
    # Share parameters with the ordinary, unfused LoRA path for the reference VJP.
    reference = copy(head)
    reference.fp32_output = False
    # Exercise an omitted head, a rank change and a completely idle slot.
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
            full = finalize_logits(head(x), vocab_size, None)
            torch.testing.assert_close(
                full[0], raw[:, :vocab_size], atol=2e-6, rtol=1e-6
            )
            full_grads = torch.autograd.grad(
                full[0], inputs, dlogits[:, :vocab_size], allow_unused=True
            )
            selected = chunked_target_logprobs(
                x,
                head,
                ids,
                5,
                target_ids=candidates,
                vocab_size=vocab_size,
                softcap=softcap,
            )
        with torch.no_grad():
            standalone = finalize_logits(head(x[:, :7]), vocab_size, None)
        torch.testing.assert_close(standalone, full[:, :7], atol=0, rtol=0)
        expected_scores = logits.log_softmax(-1).unsqueeze(0).gather(-1, candidates)
        torch.testing.assert_close(selected, expected_scores, atol=2e-6, rtol=1e-6)
        selected_dx = torch.autograd.grad(-selected[mask][:, 0].sum() * scale, x)[0]
        with use_adapter_routing(route):
            # Apply the reference adjoint through the independent, unfused projections.
            ref = torch.autograd.grad(
                reference(x), inputs, dlogits.bfloat16().unsqueeze(0), allow_unused=True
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
        for g, f, r in zip(grads, full_grads, ref, strict=True):
            if r is None:
                assert g is None and f is None
            else:
                assert g.dtype == f.dtype == r.dtype
                if g.size(0) == base.out_features:
                    assert not g[vocab_size:].count_nonzero()
                    assert not f[vocab_size:].count_nonzero()
                # Chunked BF16 products accumulate into FP32 adapter gradients.
                assert (g.float() - r.float()).norm() < 0.01 * r.float().norm()
                assert (f.float() - r.float()).norm() < 0.01 * r.float().norm()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("adapted", [True, False])
@pytest.mark.parametrize(("width", "vocab"), [(6144, 2176), (64, 251)])
@_deterministic_training()
def test_chunked_head_packed_adapter_matches_standalone(
    adapted: bool, width: int, vocab: int
) -> None:
    torch.manual_seed(441)
    base = torch.nn.Linear(
        width, vocab, bias=False, device="cuda", dtype=torch.bfloat16
    )
    head = LoRALinear(
        base.requires_grad_(False), 8, num_adapters=3, slot_ranks=(8, 7, 32)
    )
    for slot in range(3):
        torch.nn.init.normal_(head.adapter_for_slot(slot).lora_B.weight, std=0.03)
    ids = torch.randint(vocab, (1, 435), device="cuda")
    slots = torch.tensor([[0] * 43 + [1] * 134 + [2] * 258], device="cuda")
    states = torch.randn(
        *ids.shape, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    def scores(start: int, stop: int) -> torch.Tensor:
        labels = ids[:, start:stop]
        route = AdapterRouting.from_tokens(slots[:, start:stop], labels, 3)
        with use_adapter_routing(route):
            return chunked_target_logprobs(
                states[:, start:stop], head if adapted else base, labels, 128
            )

    packed = scores(0, 435)
    # Cover a single prediction and a one-row tail after two full chunks.
    for lo, hi in ((0, 43), (43, 45), (43, 172), (172, 177), (177, 435)):
        torch.testing.assert_close(
            packed[:, lo : hi - 1], scores(lo, hi), rtol=0, atol=0
        )
    inputs = [states]
    if adapted:
        adapter = head.adapter_for_slot(1)
        inputs.extend([adapter.lora_A.weight, adapter.lora_B.weight])
    grads = torch.autograd.grad(scores(43, 45).sum(), inputs)
    replay = torch.autograd.grad(scores(43, 45).sum(), inputs)
    torch.testing.assert_close(grads, replay, atol=0, rtol=0)
    dx = grads[0]
    assert dx.isfinite().all() and dx.count_nonzero()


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
@pytest.mark.parametrize("global_hook", [False, True])
def test_custom_head_preserves_forward_hooks_and_tiny_logprobs(
    global_hook: bool,
) -> None:
    head = torch.nn.Linear(32, 2, device="cuda", dtype=torch.bfloat16)
    x = torch.zeros(1, 1, 32, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(1, 1, device="cuda", dtype=torch.long)
    register = (
        torch.nn.modules.module.register_module_forward_hook
        if global_hook
        else head.register_forward_hook
    )
    with register(
        lambda module, args, logits: (
            logits.new_tensor([[18, 0]]) if module is head else None
        )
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
