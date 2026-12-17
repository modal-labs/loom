from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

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


def test_stacked_adapter_projections_read_input_once_per_slot() -> None:
    torch.manual_seed(47)
    device = torch.device("cpu")
    layers = _projections(device, torch.float64)
    reference = deepcopy(layers)
    x = torch.randn(1, 8, 32, dtype=torch.float64, requires_grad=True)
    probes = [torch.randn(1, 8, p.out_features, dtype=x.dtype) for p in layers]
    with patch.object(F, "linear", wraps=F.linear) as linear:
        outs, grads = _run(x, layers, probes, stacked=True)
        assert linear.call_count == 3 + 2 * (1 + 3)
    expected, ref_grads = _run(x, reference, probes, stacked=False)
    for t, ref in zip((*outs, *grads), (*expected, *ref_grads), strict=True):
        torch.testing.assert_close(t, ref)
    assert list(nn.ModuleList(layers).state_dict()) == list(
        nn.ModuleList(reference).state_dict()
    )


@pytest.mark.gpu
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_adapter_streams_on_nondefault_caller(stacked: bool, fused: bool) -> None:
    torch.manual_seed(71)
    device = torch.device("cuda", torch.cuda.current_device())
    caller = torch.cuda.Stream(device=device)
    with torch.cuda.stream(caller):
        layers = _projections(device, torch.float32)
        ref_layers = deepcopy(layers)
        for layer in layers:
            layer.overlap_lora = True
            layer.fuse_lora_add = fused
        x = torch.randn(1, 8, 32, device=device, requires_grad=True)
        probes = [torch.randn(1, 8, p.out_features, device=device) for p in layers]
        outs, grads = _run(x, layers, probes, stacked=stacked)
        expected, ref_grads = _run(x, ref_layers, probes, stacked=False)
        for t, ref in zip((*outs, *grads), (*expected, *ref_grads), strict=True):
            torch.testing.assert_close(t, ref, rtol=3e-4, atol=3e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("sizes", [(19, 2), (1, 64, 3), (31, 1, 8, 17)])
def test_fused_adapter_add_matches_cat_with_strided_adjoint(
    sizes: tuple[int, ...],
) -> None:
    from loom.layers.linear import _add_adapter_updates

    torch.manual_seed(103)
    base = torch.randn(
        sum(sizes), 17, device="cuda", dtype=torch.float16, requires_grad=True
    )
    parts = [
        torch.randn(n, 17, device="cuda", dtype=base.dtype, requires_grad=True)
        for n in sizes
    ]
    out = _add_adapter_updates(base, parts, fused=True)
    assert type(out.grad_fn).__name__ == "AddLoRASegmentsBackward"
    reference = base + torch.cat(parts)
    probe = torch.randn(17, sum(sizes), dtype=base.dtype, device=base.device).t()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    all_inputs = (base, *parts)
    actual = torch.autograd.grad(out, all_inputs, probe)
    expected = torch.autograd.grad(reference, all_inputs, probe)
    for t, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(t, ref, rtol=0, atol=0)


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


@pytest.mark.gpu(sm_min=90)
def test_many_adapters_group_uneven_spans() -> None:
    from loom.engine import _deterministic_training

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
