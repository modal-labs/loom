import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="the packed expert training kernels use CUDA BF16",
)
def test_fused_mixture_preserves_order_and_weight_gradients() -> None:
    from loom.kernels.expert_mix import MixExperts

    torch.manual_seed(23)
    device = "cuda"
    tokens, top_k, hidden = 7, 4, 96
    permutation = torch.randperm(tokens * top_k, device=device)
    inverse = permutation.argsort()
    values = torch.randn(
        tokens * top_k, hidden, dtype=torch.bfloat16, device=device, requires_grad=True
    )
    weights = torch.randn(
        tokens, top_k, dtype=values.dtype, device=device, requires_grad=True
    )
    sorted_rows = values[inverse].view(tokens, top_k, hidden)
    weighted = sorted_rows * weights.unsqueeze(-1)
    reference = weighted[:, 0]
    for slot in range(1, top_k):
        reference = reference + weighted[:, slot]
    fused = MixExperts.apply(values, weights, permutation, inverse, None, None)
    torch.testing.assert_close(fused, reference, atol=0, rtol=0)
    # Some callers supply a strided or expanded gradient.
    upstream = torch.randn(hidden, tokens, device=device, dtype=values.dtype).T
    expected = torch.autograd.grad(reference, (values, weights), upstream)
    actual = torch.autograd.grad(fused, (values, weights), upstream)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=0.002, rtol=0.008)
