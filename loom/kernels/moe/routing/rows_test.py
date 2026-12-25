import pytest
import torch

from loom.kernels.moe.routing.rows import CombineRows


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_constant_scores_do_not_retain_routed_outputs(device: str) -> None:
    tokens, k, width = 11, 3, 257
    order = torch.randperm(tokens * k, device=device)
    inverse = order.argsort()
    rows = torch.randn(
        tokens * k, width, dtype=torch.bfloat16, device=device, requires_grad=True
    )
    scores = torch.randn(tokens, 2 * k, device=device)[:, ::2]

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape != rows.shape
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = CombineRows.apply(rows, order, inverse, scores)
    grad = torch.randn(width, tokens, dtype=rows.dtype, device=device).T
    (actual,) = torch.autograd.grad(out, rows, grad)
    expected = grad[order // k].float() * scores.flatten()[order, None]
    torch.testing.assert_close(actual, expected.to(rows.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fp32_mixture_and_weight_gradients(device: str) -> None:
    torch.manual_seed(23)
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
    weighted = sorted_rows.float() * weights.float().unsqueeze(-1)
    reference = weighted[:, 0]
    for slot in range(1, top_k):
        reference = reference + weighted[:, slot]
    reference = reference.to(values.dtype)
    fused = CombineRows.apply(values, permutation, inverse, weights)
    torch.testing.assert_close(fused, reference, atol=0, rtol=0)
    # Some callers supply a strided or expanded gradient.
    upstream = torch.randn(hidden, tokens, device=device, dtype=values.dtype).T
    expected = torch.autograd.grad(reference, (values, weights), upstream)
    actual = torch.autograd.grad(fused, (values, weights), upstream)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=0.002, rtol=0.008)
