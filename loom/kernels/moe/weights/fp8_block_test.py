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
        assert bank.as_native() is None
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
    assert pair.as_native() is None
    actual = pair.dequantize()
    assert actual.is_contiguous()
    assert torch.equal(actual[:, ::2], gate.dequantize())
    assert torch.equal(actual[:, 1::2], up.dequantize())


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
def test_fused_decode_preserves_checkpoint_scales() -> None:
    _check_decode("cuda")
    _check_gate_up("cuda")


@pytest.mark.gpu(sm=(100, 103))
def test_native_reblocks_exact_scales_and_reuses_codes_in_both_directions() -> None:
    from torch.nn import functional as F

    torch.manual_seed(746)
    e, n, k = 3, 160, 352
    values = (
        torch.randint(-31, 32, (e, n, k), device="cuda").float().to(torch.float8_e4m3fn)
    )
    scales = torch.exp2(torch.randint(-3, 2, (e, 2, 3), device="cuda").float())

    # Integers keep both activation casts and the matrix accumulations exact.
    x = torch.randint(-7, 8, (233, k), device="cuda").bfloat16().requires_grad_()
    dy = torch.randint(-7, 8, (233, n), device="cuda").bfloat16()
    cu = torch.tensor([0, 71, 71, 233], device="cuda", dtype=torch.int32)
    for sidecar in (scales, scales.to(torch.float8_e8m0fnu)):
        bank = FP8BlockWeight(values, sidecar)
        native = bank.as_native()
        assert native is not None
        assert native.forward_operand.qdata.data_ptr() == values.data_ptr()
        assert torch.equal(
            native.materialize_adjoint().qdata.view(torch.uint8),
            values.view(torch.uint8),
        )
        y = native.project(x, cu)
        (dx,) = torch.autograd.grad(y, x, dy)
        expected = bank.dequantize()
        assert torch.equal(y, F.grouped_mm(x.detach(), expected.mT, offs=cu[1:]))
        assert torch.equal(dx, F.grouped_mm(dy, expected, offs=cu[1:]))

    scales[1, 0, 1] = 1.00001
    assert FP8BlockWeight(values, scales).as_native() is None
