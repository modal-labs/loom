import torch
from torch.nn import functional as F

from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.linear import LoRALinear, project_lora_qkv


def test_bf16_dense_lora_keeps_fp32_factor_gradients() -> None:
    torch.manual_seed(103)
    base = torch.nn.Linear(23, 13, dtype=torch.bfloat16).requires_grad_(False)
    layer = LoRALinear(base, rank=7)
    with torch.no_grad():
        layer.lora_B.weight.normal_(std=0.3)
    original = {k: p.clone() for k, p in base.named_parameters()}
    x = torch.randn(11, 23, dtype=torch.bfloat16, requires_grad=True)
    probe = torch.randn(11, 13, dtype=x.dtype)
    a, b = layer.lora_A.weight, layer.lora_B.weight
    reference = base(x) + F.linear(F.linear(x, a.bfloat16()), b.bfloat16())
    reference_grads = torch.autograd.grad(reference, (x, a, b), probe)
    actual = layer(x)
    actual.backward(probe)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    for p, expected in zip((x, a, b), reference_grads, strict=True):
        torch.testing.assert_close(p.grad, expected, atol=0, rtol=0)
    assert a.grad is not None and b.grad is not None
    assert a.dtype == b.dtype == a.grad.dtype == b.grad.dtype == torch.float32
    torch.optim.SGD((a, b), lr=0.03).step()
    for name, p in base.named_parameters():
        assert p.grad is None
        torch.testing.assert_close(p, original[name], atol=0, rtol=0)


def test_default_dense_path_inherits_ambient_autocast() -> None:
    torch.manual_seed(109)
    base = torch.nn.Linear(11, 17).requires_grad_(False)
    layer = LoRALinear(base, rank=5)
    with torch.no_grad():
        layer.lora_B.weight.normal_()
    x = torch.randn(3, 11)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = base(x) + layer.lora_B(layer.lora_A(x))
        actual = layer(x)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_bf16_factors_match_individual_adapters() -> None:
    torch.manual_seed(3737)
    base = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16).requires_grad_(
        False
    )
    layer = LoRALinear(base, rank=8, num_adapters=2, slot_ranks=(5, 8))
    x = torch.randn(1, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    slots = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    deltas = []
    for slot in range(2):
        a, b = layer.adapter_for_slot(slot).active_weights()
        torch.nn.init.normal_(b)
        low = F.linear(x[slots == slot], a.bfloat16())
        deltas.append(F.linear(low, b.bfloat16()))
    expected = base(x) + torch.cat(deltas).view_as(x)
    with use_adapter_routing(AdapterRouting.from_tokens(slots, slots, 2)):
        (actual,) = project_lora_qkv(x, (layer,))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, *(p for p in layer.parameters() if p.requires_grad))
    probe = torch.randn_like(x)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, probe),
        torch.autograd.grad(expected, inputs, probe),
        rtol=0,
        atol=0,
    )
