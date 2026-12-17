from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.engine import _deterministic_training, _lora_matmul
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.linear import LoRALinear, project_attention_qkv, project_lora_qkv

type QKV = tuple[LoRALinear, LoRALinear, LoRALinear]


def _projections(device: torch.device, dtype: torch.dtype) -> QKV:
    layers = []
    for out, ranks in ((32, (3, 4)), (8, (2, 3)), (8, (4, 2))):
        base = nn.Linear(32, out, device=device, dtype=dtype).requires_grad_(False)
        layer = LoRALinear(base, ranks[0], num_adapters=2, slot_ranks=ranks)
        with torch.no_grad():
            for slot in range(2):
                layer.adapter_for_slot(slot).lora_B.weight.normal_(std=0.02)
        layers.append(layer)
    q, k, v = layers
    return q, k, v


def _run(
    x: Tensor, layers: QKV, probes: list[Tensor], *, stacked: bool
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    slots = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1], device=x.device).expand(1, -1)
    routing = AdapterRouting.from_tokens(slots, slots, num_adapters=2)
    # Give the two branches a common dX edge on the caller, as in the model.
    hidden = x.view_as(x)
    with use_adapter_routing(routing):
        outputs = (
            project_lora_qkv(hidden, layers)
            if stacked
            else tuple(p(hidden) for p in layers)
        )
    grads = torch.autograd.grad(
        outputs,
        (x, *(p for p in nn.ModuleList(layers).parameters() if p.requires_grad)),
        probes,
    )
    return outputs, grads


def test_stacked_adapter_projections_read_input_once_per_pack() -> None:
    torch.manual_seed(47)
    device = torch.device("cpu")
    layers = _projections(device, torch.float64)
    reference = deepcopy(layers)
    x = torch.randn(1, 8, 32, dtype=torch.float64, requires_grad=True)
    probes = [torch.randn(1, 8, p.out_features, dtype=x.dtype) for p in layers]
    from loom.kernels.moe.grouped_linear import grouped_linear

    with patch(
        "loom.kernels.moe.grouped_linear.grouped_linear", wraps=grouped_linear
    ) as linear:
        outs, grads = _run(x, layers, probes, stacked=True)
        assert linear.call_count == 1 + 3
    expected, ref_grads = _run(x, reference, probes, stacked=False)
    for t, ref in zip((*outs, *grads), (*expected, *ref_grads), strict=True):
        torch.testing.assert_close(t, ref)
    assert list(nn.ModuleList(layers).state_dict()) == list(
        nn.ModuleList(reference).state_dict()
    )


@pytest.mark.gpu
def test_stacked_adapter_projections_on_nondefault_stream() -> None:
    torch.manual_seed(71)
    device = torch.device("cuda", torch.cuda.current_device())
    caller = torch.cuda.Stream(device=device)
    with torch.cuda.stream(caller):
        layers = _projections(device, torch.float32)
        ref_layers = deepcopy(layers)
        x = torch.randn(1, 8, 32, device=device, requires_grad=True)
        probes = [torch.randn(1, 8, p.out_features, device=device) for p in layers]
        outs, grads = _run(x, layers, probes, stacked=True)
        expected, ref_grads = _run(x, ref_layers, probes, stacked=False)
        for t, ref in zip((*outs, *grads), (*expected, *ref_grads), strict=True):
            torch.testing.assert_close(t, ref, rtol=3e-4, atol=3e-5)


@pytest.mark.gpu
def test_single_active_adapter_uses_stacked_qkv() -> None:
    from loom.kernels.moe.grouped_linear import grouped_linear

    device = torch.device("cuda")
    layers = _projections(device, torch.bfloat16)
    reference = deepcopy(layers)
    slots = torch.ones(8, device=device, dtype=torch.long)
    routing = AdapterRouting.from_tokens(slots, slots, 2)
    x = torch.randn(8, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    with (
        use_adapter_routing(routing),
        patch(
            "loom.kernels.moe.grouped_linear.grouped_linear", wraps=grouped_linear
        ) as calls,
    ):
        outputs = project_attention_qkv(x, layers)
        assert calls.call_count == 1 + 3
    expected = tuple(
        F.linear(other, layer.weight) + layer._update(other, layer.adapter_for_slot(1))
        for layer in reference
    )
    probes = [torch.randn_like(y) for y in outputs]
    torch.autograd.backward(outputs, probes)
    torch.autograd.backward(expected, probes)
    torch.testing.assert_close(x.grad, other.grad, rtol=0.03, atol=0.03)
    for (name, param), ref in zip(
        nn.ModuleList(layers).named_parameters(),
        nn.ModuleList(reference).parameters(),
        strict=True,
    ):
        if param.grad is None:
            assert ref.grad is None
        else:
            assert "extra_adapters.0" in name
            torch.testing.assert_close(param.grad, ref.grad, rtol=0.03, atol=0.03)


@pytest.mark.gpu
@_deterministic_training()
@_lora_matmul()
def test_stacked_qkv_with_disabled_neighbor() -> None:
    torch.manual_seed(41)
    device = torch.device("cuda")
    layers = _projections(device, torch.bfloat16)
    for layer in layers:
        layer.rank = 0
    x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    slots = torch.arange(len(x), device=device).ge(3).long()
    params = tuple(p for p in nn.ModuleList(layers).parameters() if p.requires_grad)
    probes = tuple(
        torch.randn(len(x), p.out_features, dtype=x.dtype, device=device)
        for p in layers
    )

    def run(start: int) -> tuple[Tensor | None, ...]:
        rows = x[start:].requires_grad_()
        routing = AdapterRouting.from_tokens(slots[start:], slots[start:], 2)
        with use_adapter_routing(routing):
            outputs = project_attention_qkv(rows, layers)
        dx, *grads = torch.autograd.grad(
            outputs,
            (rows, *params),
            tuple(p[start:] for p in probes),
            allow_unused=True,
        )
        return *(y[-5:] for y in outputs), dx[-5:], *grads

    torch.testing.assert_close(run(0), run(3), rtol=0, atol=0)


@pytest.mark.gpu(sm_min=90)
def test_many_adapters_group_uneven_spans() -> None:
    torch.manual_seed(547)
    count = 16
    slots = torch.repeat_interleave(
        torch.arange(1, count + 1), torch.arange(5, count + 5)
    ).cuda()
    route = AdapterRouting.from_tokens(slots, slots, count + 1)
    layers = []
    for n in (128, 64, 64):
        base = nn.Linear(128, n, bias=False, device="cuda", dtype=torch.bfloat16)
        layer = LoRALinear(base.requires_grad_(False), 8, num_adapters=count + 1)
        for i in range(count + 1):
            nn.init.normal_(layer.adapter_for_slot(i).lora_B.weight, std=0.02)
        layers.append(layer)
    q, k, v = layers
    x = torch.randn(
        1, slots.numel(), 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    inputs = (x, *(p for p in nn.ModuleList(layers).parameters() if p.requires_grad))

    with _deterministic_training(), use_adapter_routing(route):
        outputs = project_lora_qkv(x, (q, k, v))
        probes = tuple(torch.randn_like(y) for y in outputs)
        grads = torch.autograd.grad(outputs, inputs, probes, allow_unused=True)
        # For each slot use independent GEMMs and its exact local token count.
        expected = []
        for layer in layers:
            parts = []
            for slot, start, end in route.spans:
                a, b = layer.adapter_for_slot(slot).active_weights()
                rows = x[:, start:end]
                parts.append(F.linear(F.linear(rows, a.bfloat16()), b.bfloat16()))
            expected.append(F.linear(x, layer.weight) + torch.cat(parts, 1))
        reference = torch.autograd.grad(expected, inputs, probes, allow_unused=True)
    assert grads[1:3] == (None, None)
    for actual, ref in zip((*outputs, *grads), (*expected, *reference), strict=True):
        if ref is None:
            assert actual is None
        else:
            assert actual is not None
            assert (actual.float() - ref.float()).norm() < 0.02 * ref.float().norm()


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
@_lora_matmul()
def test_mixed_rank_projections_match_standalone() -> None:
    torch.manual_seed(93)
    # Short spans and a long reduction trigger different cuBLAS split-K choices.
    ranks = (8, 32, 64)
    sizes = (4158, 2546, 9680)
    base = nn.Linear(6144, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    layer = LoRALinear(base.requires_grad_(False), 64, num_adapters=3, slot_ranks=ranks)
    for i in range(3):
        nn.init.normal_(layer.adapter_for_slot(i).lora_B.weight, std=0.05)
    x = torch.randn(sum(sizes), 6144, device="cuda", dtype=torch.bfloat16)
    ids = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes)).cuda()
    dy = torch.randn(len(ids), 256, device="cuda", dtype=x.dtype)
    a, b = layer.adapter_for_slot(1).active_weights()
    span = slice(sizes[0], sizes[0] + sizes[1])

    def run(s: slice) -> tuple[Tensor, ...]:
        rows = x[s].requires_grad_()
        with use_adapter_routing(AdapterRouting.from_tokens(ids[s], ids[s], 3)):
            y = layer(rows)
            dx, da, db = torch.autograd.grad(y, (rows, a, b), dy[s])
        return y, dx, da, db

    scores, dx, da, db = run(slice(None))
    torch.testing.assert_close(
        (scores[span], dx[span], da, db), run(span), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "parts, device",
    [
        ((3,), "cpu"),
        ((1, 2), "cpu"),
        ((2, 1), "cpu"),
        ((1, 1, 1), "cpu"),
        pytest.param((1, 2), "cuda", marks=pytest.mark.gpu),
    ],
)
def test_accumulate_document_gradients_in_order(
    parts: tuple[int, ...], device: str
) -> None:
    # FP32 addition isn't associative. Adding the second and third terms
    # together first would lose the final unit, even for FP32 master weights.
    p = nn.Parameter(torch.zeros(1, device=device))
    unused = nn.Parameter(torch.zeros(1))
    unused.grad = torch.tensor([3.0])
    contributions = iter((2.0**30, -(2.0**30), 1.0))
    for count in parts:
        routing = AdapterRouting.from_documents(
            torch.zeros(count, dtype=torch.long), (1,) * count, (0,) * count
        )
        with routing.accumulate_documents([[p, unused]]) as route:
            terms = [
                route.weights(i).get(p, p) * next(contributions) for i in range(count)
            ]
            torch.stack(terms).sum().backward()
    assert p.grad is not None and p.grad.item() == 1.0
    assert unused.grad is not None and unused.grad.item() == 3.0


def test_failed_document_forward_preserves_prior_gradients() -> None:
    routing = AdapterRouting.from_documents(
        torch.zeros(2, dtype=torch.long), (1, 1), (0, 0)
    )
    p = nn.Parameter(torch.zeros(1))
    prior = p.grad = torch.ones_like(p)
    with (
        pytest.raises(RuntimeError, match="aborted"),
        routing.accumulate_documents([[p]]),
    ):
        raise RuntimeError("aborted")
    assert p.grad is prior
