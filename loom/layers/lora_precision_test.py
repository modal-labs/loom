import pytest
import torch
from torch.nn import functional as F

from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.linear import LoRALinear, project_lora_qkv
from loom.parameter_policy import configure_parameter_numerics


@pytest.mark.parametrize(
    "policy",
    [
        {"lora_A": torch.float32},
        {"lora_B": torch.float16},
        {"lora_A": torch.float16, "lora_B": torch.float32},
    ],
)
def test_dense_factor_precision_matches_explicit_casts(
    policy: dict[str, torch.dtype],
) -> None:
    torch.manual_seed(103)
    base = torch.nn.Linear(23, 13, dtype=torch.bfloat16).requires_grad_(False)
    layer = LoRALinear(base, rank=7)
    with torch.no_grad():
        layer.lora_B.weight.normal_(std=0.3)
    layer.compute_dtypes.update(policy)
    original = {k: p.clone() for k, p in base.named_parameters()}
    x = torch.randn(11, 23, dtype=torch.bfloat16, requires_grad=True)
    probe = torch.randn(11, 13, dtype=x.dtype)
    a, b = layer.lora_A.weight, layer.lora_B.weight
    ad = policy.get("lora_A", x.dtype)
    bd = policy.get("lora_B", x.dtype)
    reference = F.linear(x, base.weight, base.bias) + F.linear(
        F.linear(x.to(ad), a.to(ad)).to(bd), b.to(bd)
    ).to(x.dtype)
    reference_grads = torch.autograd.grad(reference, (x, a, b), probe)
    # An outer AMP scope must not silently change explicit FP32/FP16 GEMMs.
    with torch.autocast("cpu", dtype=torch.bfloat16):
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
    assert not layer.compute_dtypes
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_factor_precision_is_per_adapter() -> None:
    torch.manual_seed(3737)
    base = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16).requires_grad_(
        False
    )
    layer = LoRALinear(base, rank=8, num_adapters=2)
    configure_parameter_numerics(
        layer, {"extra_adapters.0.lora_*.weight": {"forward": "fp32"}}
    )
    x = torch.randn(1, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    slots = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    deltas = []
    for slot, dtype in enumerate((torch.bfloat16, torch.float32)):
        a, b = layer.adapter_for_slot(slot).active_weights()
        torch.nn.init.normal_(b)
        low = F.linear(x[slots == slot].to(dtype), a.to(dtype))
        deltas.append(F.linear(low, b.to(dtype)).to(x.dtype))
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
