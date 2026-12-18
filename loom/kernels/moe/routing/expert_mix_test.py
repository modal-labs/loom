import pytest
import torch


@pytest.mark.parametrize(
    "device,ordered",
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=pytest.mark.gpu),
        pytest.param("cuda", True, marks=pytest.mark.gpu),
    ],
)
def test_constant_scores_do_not_retain_routed_outputs(
    device: str, ordered: bool
) -> None:
    from loom.kernels.moe.routing.rows import CombineRows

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
        if ordered:
            from loom.kernels.moe.routing.expert_mix import ordered_sum

            out = ordered_sum(rows, scores, order, inverse)
        else:
            out = CombineRows.apply(rows, order, inverse, scores)
    grad = torch.randn(width, tokens, dtype=rows.dtype, device=device).T
    (actual,) = torch.autograd.grad(out, rows, grad)
    expected = grad[order // k].float() * scores.flatten()[order, None]
    torch.testing.assert_close(actual, expected.to(rows.dtype), atol=0, rtol=0)


@pytest.mark.gpu(sm_min=80)
def test_fused_mixture_preserves_order_and_weight_gradients() -> None:
    from loom.kernels.moe.routing.expert_mix import MixExperts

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
    fused = MixExperts.apply(values, weights, permutation, inverse)
    torch.testing.assert_close(fused, reference, atol=0, rtol=0)
    # Some callers supply a strided or expanded gradient.
    upstream = torch.randn(hidden, tokens, device=device, dtype=values.dtype).T
    expected = torch.autograd.grad(reference, (values, weights), upstream)
    actual = torch.autograd.grad(fused, (values, weights), upstream)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=0.002, rtol=0.008)
