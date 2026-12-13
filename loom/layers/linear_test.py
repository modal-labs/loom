import pytest
import torch
from torch import nn
from torch.nn import functional as F

from loom.layers import Linear, LoRALinear, attach_lora


def test_weight_precision_matches_explicit_gemm_and_keeps_fp32_gradient() -> None:
    torch.manual_seed(17)
    layer = Linear(23, 13, bias=False)
    layer.compute_dtypes["weight"] = torch.bfloat16
    original = layer.weight.detach().clone()
    x = torch.randn(7, 23, requires_grad=True)
    probe = torch.randn(7, 13)
    ref = F.linear(x.bfloat16(), layer.weight.bfloat16()).float()
    expected_dx, expected_dw = torch.autograd.grad(ref, (x, layer.weight), probe)
    with torch.autocast("cpu", dtype=torch.float16):
        y = layer(x)
    y.backward(probe)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    torch.testing.assert_close(x.grad, expected_dx, atol=0, rtol=0)
    torch.testing.assert_close(layer.weight.grad, expected_dw, atol=0, rtol=0)
    assert layer.weight.grad is not None
    assert y.dtype == layer.weight.dtype == layer.weight.grad.dtype == torch.float32
    torch.optim.SGD(layer.parameters(), lr=0.1).step()
    assert not torch.equal(original, layer.weight)


def test_linear_default_matches_torch_checkpoint_and_autocast() -> None:
    torch.manual_seed(19)
    original = nn.Linear(11, 9)
    layer = Linear(11, 9)
    layer.load_state_dict(original.state_dict(), strict=True)
    original.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(3, 11)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(layer(x), original(x), rtol=0, atol=0)
    layer.compute_dtypes["weight"] = torch.bfloat16
    with pytest.raises(ValueError, match="bias-free"):
        layer(x)


def test_attach_preserves_base_operand_policy_and_adapter_autocast() -> None:
    torch.manual_seed(23)
    model = nn.Module()
    base = Linear(17, 15, bias=False)
    base.compute_dtypes["weight"] = torch.bfloat16
    model.proj = base
    setattr(model, "lora_targets", ("proj",))
    weight = base.weight
    x = torch.randn(5, 17)
    before = base(x)
    attach_lora(model, rank=3)
    assert isinstance(model.proj, LoRALinear)
    assert model.proj.compute_dtypes == {"weight": torch.bfloat16}
    assert model.proj.weight is weight and not weight.requires_grad
    torch.testing.assert_close(model.proj(x), before, rtol=0, atol=0)
    with torch.no_grad():
        model.proj.lora_B.weight.normal_()
    with torch.autocast("cpu", dtype=torch.float16):
        delta = model.proj.lora_B(model.proj.lora_A(x))
        actual = model.proj(x)
    assert delta.dtype == torch.float16
    torch.testing.assert_close(actual, before + delta, rtol=0, atol=0)


def test_lora_rejects_linear_with_custom_forward_before_freezing() -> None:
    from loom.layers import attach_lora

    class ScaledLinear(torch.nn.Linear):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return 2 * super().forward(input)

    model = torch.nn.Sequential(ScaledLinear(3, 4))
    setattr(model, "lora_targets", ("0",))
    with pytest.raises(ValueError, match="plain nn.Linear"):
        attach_lora(model, rank=1)
    assert isinstance(model[0], ScaledLinear)
    assert model[0].weight.requires_grad
