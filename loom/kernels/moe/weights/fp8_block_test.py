from __future__ import annotations

import pytest
import torch

from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
from loom.numerics import DType


def _check_decode(device: str) -> None:
    torch.manual_seed(1009)
    e, n, k = 2, 147, 259
    values = torch.randn(e, n, k, device=device).to(torch.float8_e4m3fn)
    scales = torch.rand(e, 2, 3, device=device) * 0.05
    codes = scales.to(torch.float8_e8m0fnu)
    codes.view(torch.uint8)[0, 1, 0] = 0
    codes.view(torch.uint8)[1, 1, 2] = 255
    for sidecar in (scales, codes):
        bank = FP8BlockWeight(values, sidecar)
        assert bank.format is DType.FP8_BLOCK
        assert bank.storage_bytes == values.nbytes + sidecar.nbytes
        expanded = sidecar.float().repeat_interleave(128, 1).repeat_interleave(128, 2)
        expected = (values.float() * expanded[:, :n, :k]).bfloat16()
        torch.testing.assert_close(
            bank.dequantize(), expected, atol=0, rtol=0, equal_nan=True
        )


def _check_gate_up(device: str) -> None:
    # Each projection changes row scale after 128 gate/up pairs.
    e, n, k = 2, 160, 192
    gate = FP8BlockWeight(
        torch.randn(e, n, k, device=device).to(torch.float8_e4m3fn),
        torch.exp2(torch.arange(-10, -2, device=device).float()).reshape(e, 2, 2),
    )
    up = FP8BlockWeight(
        torch.randn(e, n, k, device=device).to(torch.float8_e4m3fn),
        torch.exp2(torch.arange(-2, 6, device=device).float())
        .reshape(e, 2, 2)
        .to(torch.float8_e8m0fnu),
    )
    pair = FP8BlockWeight.from_gate_up(gate, up)
    assert pair.shape == (e, 2 * n, k)
    assert pair.storage_bytes == gate.storage_bytes + up.storage_bytes
    actual = pair.dequantize()
    assert actual.is_contiguous()
    assert torch.equal(actual[:, ::2], gate.dequantize())
    assert torch.equal(actual[:, 1::2], up.dequantize())

    x = torch.randn(73, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 19, 73], device=device, dtype=torch.int32)

    def project(weight: FP8BlockWeight | torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] >= 10:
            from loom.kernels.moe.cute_mlp import _project_bank

            return _project_bank(x, weight, cu)
        from loom.kernels.moe.torch_mlp import _reference_projection

        return _reference_projection(x, weight, cu[1:])

    def save(t: torch.Tensor) -> torch.Tensor:
        # Only the offsets survive forward. Decode the bank again for dX.
        assert t.dtype == torch.int32
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        y = project(pair)
    ref = project(actual)
    dy = torch.randn_like(y)
    assert torch.equal(y, ref)
    assert torch.equal(
        torch.autograd.grad(y, x, dy)[0], torch.autograd.grad(ref, x, dy)[0]
    )


def test_checkpoint_layout_and_partial_blocks() -> None:
    _check_decode("cpu")
    _check_gate_up("cpu")
    values = torch.zeros(1, 128, 160, dtype=torch.float8_e4m3fn)
    scales = torch.ones(1, 1, 2)
    with pytest.raises(ValueError, match="equal shape"):
        FP8BlockWeight.from_gate_up(
            FP8BlockWeight(values, scales), FP8BlockWeight(values[:, :50], scales)
        )
    with pytest.raises(ValueError, match="E4M3FN"):
        FP8BlockWeight(values.view(torch.uint8), scales)
    with pytest.raises(ValueError, match="FP32"):
        FP8BlockWeight(values, scales.bfloat16())
    with pytest.raises(ValueError, match="128x128"):
        FP8BlockWeight(values, scales[:, :, :1])
    with pytest.raises(ValueError, match="frozen"):
        FP8BlockWeight(values, scales.requires_grad_())


@pytest.mark.gpu(sm=(90, 100, 103))
def test_bf16_decode_preserves_checkpoint_scales() -> None:
    _check_decode("cuda")
    _check_gate_up("cuda")
