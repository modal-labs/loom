import pytest
import torch
from torch import nn
from torch.nn import functional as F

from loom.layers import Linear, LoRALinear, attach_lora


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize("outputs", [128, 512])
@torch.no_grad()
def test_single_token_biased_linear_matches_packed(outputs: int) -> None:
    from loom.engine import _deterministic_training

    # GPT-OSS-120B router and K/V dimensions. Only a few rows hit the
    # rounding boundary, so check a range of inputs one token at a time.
    torch.manual_seed(317)
    layer = Linear(2880, outputs, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 2048, 2880, device="cuda", dtype=torch.bfloat16)
    with _deterministic_training():
        packed = layer(x)[:, :128]
        single = torch.cat([layer(row) for row in x[:, :128].split(1, dim=1)], dim=1)
    assert torch.equal(single.view(torch.int16), packed.view(torch.int16))


def test_linear_autocast_keeps_fp32_gradients() -> None:
    torch.manual_seed(17)
    layer = Linear(23, 13)
    original = layer.weight.detach().clone()
    x = torch.randn(7, 23, requires_grad=True)
    probe = torch.randn(7, 13)
    ref = F.linear(x.bfloat16(), layer.weight.bfloat16())
    expected_dx, expected_dw = torch.autograd.grad(ref, (x, layer.weight), probe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = layer(x)
    y.backward(probe)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    torch.testing.assert_close(x.grad, expected_dx, atol=0, rtol=0)
    torch.testing.assert_close(layer.weight.grad, expected_dw, atol=0, rtol=0)
    assert layer.weight.grad is not None
    assert y.dtype == torch.bfloat16
    assert layer.weight.dtype == layer.weight.grad.dtype == torch.float32
    torch.optim.SGD(layer.parameters(), lr=0.1).step()
    assert not torch.equal(original, layer.weight)


def test_biased_linear_matches_torch_checkpoint_and_autocast() -> None:
    torch.manual_seed(19)
    original = nn.Linear(11, 9)
    layer = Linear(11, 9, bias=True)
    layer.load_state_dict(original.state_dict(), strict=True)
    original.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(3, 11)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(layer(x), original(x), rtol=0, atol=0)


def test_attach_preserves_base_weight_and_adapter_autocast() -> None:
    torch.manual_seed(23)
    model = nn.Module()
    base = Linear(17, 15)
    model.proj = base
    setattr(model, "lora_targets", ("proj",))
    weight = base.weight
    x = torch.randn(5, 17)
    before = base(x)
    attach_lora(model, rank=3)
    assert isinstance(model.proj, LoRALinear)
    assert model.proj.weight is weight and not weight.requires_grad
    torch.testing.assert_close(model.proj(x), before, rtol=0, atol=0)
    with torch.no_grad():
        model.proj.lora_B.weight.normal_()
    with torch.autocast("cpu", dtype=torch.float16):
        delta = model.proj.lora_B(model.proj.lora_A(x))
        expected = base(x) + delta
        actual = model.proj(x)
    assert actual.dtype == delta.dtype == torch.float16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


@pytest.mark.gpu(sm=(100, 103))
def test_frozen_mxfp8_lora_rounding() -> None:
    from loom import BlockScaledTensor, DType
    from loom.kernels.rounding import RoundingKey

    torch.manual_seed(19)
    base = Linear(128, 128, device="cuda", weight_format=DType.MXFP8)
    assert isinstance(base.weight, BlockScaledTensor)
    base.weight.blocks.copy_(torch.randn(128, 128, device="cuda"))
    base.weight.scales.fill_(122)
    layer = LoRALinear(base, rank=16)
    layer.grad_key = RoundingKey(42, "cuda")
    a, b = layer.active_weights()
    nn.init.normal_(b, std=0.02)
    x = torch.randn(93, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)

    def run(visit: int) -> tuple[torch.Tensor, ...]:
        y = layer(x, pass_index=visit)
        return y, *torch.autograd.grad(y, (x, a, b), dy)

    first, second = run(0), run(1)
    for i, (one, two, replay) in enumerate(zip(first, second, run(1), strict=True)):
        assert torch.equal(two, replay)
        assert torch.equal(one, two) == (i != 1)  # Only dX uses the rounded dY.


@pytest.mark.gpu(sm=(90, 100, 103))
def test_fp8_block_linear_lora() -> None:
    from loom.block_scaled_tensor import BlockScaledTensor
    from loom.hardware import training_gpu_family
    from loom.numerics import DType
    from loom.parameter_policy import configure_parameter_numerics

    torch.manual_seed(123)
    n, k = 384, 640
    base = Linear(k, n, device="cuda", weight_format=DType.FP8_BLOCK)
    assert isinstance(base.weight, BlockScaledTensor)
    values, scales = base.weight.parts
    values.copy_(torch.randn(n, k, device="cuda"))
    scales.uniform_(0, 1 / 32)
    layer = LoRALinear(base, rank=32)
    a, b = layer.active_weights()
    nn.init.normal_(b, std=0.04)
    x = torch.randn(2, 521, k, device="cuda", dtype=torch.bfloat16)
    x[0, 0, :128] = 0
    x.requires_grad_()
    dy = torch.randn(*x.shape[:-1], n, device=x.device, dtype=x.dtype)
    saved = []

    def record(t: torch.Tensor) -> torch.Tensor:
        saved.append((t.shape, t.dtype))
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        actual = layer(x)
    assert (values.shape, torch.bfloat16) not in saved
    assert (values.shape, values.dtype) in saved
    dx, da, db = torch.autograd.grad(actual, (x, a, b), dy)
    w = values.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
    lora = F.linear(F.linear(x, a.bfloat16()), b.bfloat16())
    policy = configure_parameter_numerics(layer)["weight"]
    assert policy.storage == DType.FP8_BLOCK and policy.backward == DType.BF16
    if training_gpu_family(x.device) == "blackwell":
        assert policy.forward == DType.BF16
        ref = F.linear(x.detach(), w.bfloat16()) + lora
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    else:
        assert policy.forward == DType.FP8_BLOCK
        groups = x.detach().float().unflatten(-1, (-1, 128))
        sx = groups.abs().amax(-1, keepdim=True) / 448
        sx.masked_fill_(sx == 0, 1)
        xq = ((groups / sx).to(values.dtype).float() * sx).flatten(-2)
        ref = (xq @ w.T).bfloat16() + lora
        assert (actual - ref).float().norm() < 0.004 * ref.float().norm()
    dxa, da_ref, db_ref = torch.autograd.grad(lora, (x, a, b), dy)
    torch.testing.assert_close(dx, dy @ w.bfloat16() + dxa, rtol=0, atol=0)
    torch.testing.assert_close(da, da_ref, rtol=0, atol=0)
    torch.testing.assert_close(db, db_ref, rtol=0, atol=0)
