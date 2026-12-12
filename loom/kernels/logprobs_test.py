from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("index_dtype", "k"), [(torch.int64, 1), (torch.int32, 3)])
def test_fused_logprobs_extract(index_dtype: torch.dtype, k: int) -> None:
    from loom import fused_logprobs_extract

    torch.manual_seed(45)
    x = torch.randn(4, 8749, device="cuda", dtype=torch.float32)
    x[0].fill_(-100)
    x[0, 0], x[0, -1] = 0, 18
    x[1, 1] = x[1, -1] = 10
    ids = torch.tensor(
        [[8748, 8748, -100], [1, 8748, 1], [13, 0, -100], [-100, -100, -100]],
        device="cuda",
        dtype=index_dtype,
    )[:, :k]
    values = fused_logprobs_extract(x.requires_grad_(), ids)
    ref = x.detach().double().requires_grad_()
    columns = ids.long().clamp_min(0)
    expected = ref.log_softmax(-1).gather(1, columns).masked_fill(ids == -100, 0)
    weights = torch.linspace(2, -1, ids.numel(), device="cuda").view_as(ids)
    (dx,) = torch.autograd.grad(values, x, weights)
    (grad,) = torch.autograd.grad(expected, ref, weights.double())
    # A larger absolute tolerance would accept zero loss and gradient at margin 18.
    torch.testing.assert_close(values, expected.float(), atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(dx, grad.float(), atol=1e-12, rtol=1e-5)
    # Changing the batch size must leave each row's reduction tree unchanged.
    for part in (slice(0, 1), slice(1, 4)):
        rows = x[part]
        scores = fused_logprobs_extract(rows, ids[part])
        (g,) = torch.autograd.grad(scores, rows, weights[part])
        assert torch.equal(scores.view(torch.int32), values[part].view(torch.int32))
        assert torch.equal(g.view(torch.int32), dx[part].view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_logprobs_extract_requires_fp32_and_matrix_targets() -> None:
    from loom import fused_logprobs_extract

    x = torch.zeros(3, 8, device="cuda", dtype=torch.float32)
    ids = torch.zeros(3, 1, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError, match="FP32"):
        fused_logprobs_extract(x.bfloat16(), ids)
    with pytest.raises(ValueError, match="target_tokens"):
        fused_logprobs_extract(x, ids[:, 0])
