import pytest
import torch
from loom.engine import chunked_target_logprobs


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused classifier requires CUDA"
)
def test_frozen_head_matches_logprobs_and_nonuniform_adjoints():
    torch.manual_seed(273)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    head = torch.nn.Linear(
        64, 2301, bias=True, device="cuda", dtype=dtype
    ).requires_grad_(False)
    ids = torch.randint(2301, (2, 17), device="cuda")
    ids[:, 5] = -100
    x = torch.randn(2, 17, 64, dtype=dtype, device="cuda").requires_grad_()
    other = x.detach().clone().requires_grad_()
    upstream = torch.linspace(-1.5, 2.5, 32, device="cuda").reshape(2, 16)
    upstream[:, 1::3] = 0
    expected = chunked_target_logprobs(x, head, ids, 7)
    expected.backward(upstream)
    head.loom_head_backend = "fused"
    saved = []

    def save(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        actual = chunked_target_logprobs(other, head, ids, 7)
    assert saved == [(32, 64)]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-6)
    actual.backward(upstream)
    assert (other.grad[:, 4] == 0).all()
    assert (other.grad[:, :-1][:, 1::3] == 0).all()
    assert (other.grad[:, -1] == 0).all()
    relative = (other.grad.float() - x.grad.float()).norm() / x.grad.float().norm()
    assert relative.item() < 0.007
    with torch.no_grad():
        torch.testing.assert_close(
            chunked_target_logprobs(other, head, ids, 7), expected, atol=2e-5, rtol=2e-6
        )


def test_fused_classifier_rejects_trainable_weights():
    pytest.importorskip("triton")
    head = torch.nn.Linear(4, 10)
    head.loom_head_backend = "fused"
    with pytest.raises(ValueError, match="frozen linear classifier"):
        chunked_target_logprobs(
            torch.zeros(1, 3, 4), head, torch.ones(1, 3, dtype=torch.long), 2
        )
