from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from loom.layers.expert_lora import ExpertLoRA
from loom.layers.linear import LoRALinear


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


@pytest.mark.parametrize("same_shared_dtype", [True, False])
@pytest.mark.parametrize("source_projection", [False, True])
def test_expert_factor_precision_matches_individual_gemms(
    same_shared_dtype: bool,
    source_projection: bool,
) -> None:
    torch.manual_seed(107)
    adapter = ExpertLoRA(hidden=19, intermediate=17, experts=3, rank=5, device="cpu")
    policy = {
        "gate_A": torch.float32,
        "up_A": torch.float32 if same_shared_dtype else torch.float16,
        # gate_B intentionally follows the original BF16 activation.
        "up_B": torch.float16,
        "down_A": torch.float16,
        "down_B": torch.float32,
    }
    adapter.compute_dtypes.update(policy)
    with torch.no_grad():
        for b in (adapter.gate_B, adapter.up_B, adapter.down_B):
            b.normal_(std=0.3)
    dtype = torch.bfloat16
    x = torch.randn(5, 19, dtype=dtype, requires_grad=True)
    activated = torch.randn(7, 17, dtype=dtype, requires_grad=True)
    tokens = torch.tensor([0, 2, 1, 0, 4, 2, 3])
    counts = (3, 0, 4)
    ends = torch.tensor([3, 3, 7], dtype=torch.int32)

    def grouped(
        rows: torch.Tensor, bank: torch.Tensor, precision: torch.dtype
    ) -> torch.Tensor:
        return torch.cat(
            [
                F.linear(part.to(precision), w.to(precision))
                for part, w in zip(rows.split(counts), bank, strict=True)
            ]
        )

    def expected_input(name: str) -> torch.Tensor:
        a_dtype, b_dtype = policy[f"{name}_A"], policy.get(f"{name}_B", dtype)
        a, b = getattr(adapter, f"{name}_A"), getattr(adapter, f"{name}_B")
        rows = F.linear(x.to(a_dtype), a.to(a_dtype)).index_select(0, tokens)
        return grouped(rows, b, b_dtype).to(dtype)

    down_rows = grouped(activated, adapter.down_A, policy["down_A"])
    expected = (
        expected_input("gate"),
        expected_input("up"),
        F.linear(down_rows.float(), adapter.down_B).to(dtype),
    )
    params = tuple(adapter.parameters())
    probes = tuple(torch.randn_like(z) for z in expected)
    reference_grads = torch.autograd.grad(expected, (x, activated, *params), probes)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with patch.object(F, "linear", wraps=F.linear) as linear:
            shared = adapter.source_gate_up(x) if source_projection else None
            gate, up = adapter.gate_up(x, tokens, ends, source_lora=shared)
        assert linear.call_count == (1 if same_shared_dtype else 2)
        result = (gate, up, adapter.down(activated, ends))
    for actual, wanted in zip(result, expected, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    torch.autograd.backward(result, probes)
    for p, expected_grad in zip((x, activated, *params), reference_grads, strict=True):
        # Concatenating gate/up into one GEMM changes the order of the shared dX sum.
        if p is x and same_shared_dtype:
            torch.testing.assert_close(p.grad, expected_grad, rtol=0.02, atol=0.01)
        else:
            torch.testing.assert_close(p.grad, expected_grad, rtol=0, atol=0)
    assert all(
        p.grad is not None
        and p.dtype == p.grad.dtype == torch.float32
        and p.grad.count_nonzero()
        for p in params
    )
