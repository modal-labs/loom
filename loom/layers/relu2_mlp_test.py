from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from loom.kernels.moe.grouped_linear import grouped_linear
from loom.kernels.relu2_mlp import relu2
from loom.layers.linear import LoRALinear
from loom.layers.relu2_mlp import relu2_mlp, saved_preactivation
from loom.numerics import DType


def _close(got: Tensor, want: Tensor, tolerance: float) -> None:
    assert (got - want).float().norm() <= tolerance * want.float().norm()


@pytest.mark.gpu(sm_min=90)
def test_dense_relu2_lora_replay() -> None:
    torch.manual_seed(31)
    width, inner, rows = 128, 288, 137

    def projection(k: int, n: int) -> LoRALinear:
        base = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        layer = LoRALinear(base.requires_grad_(False), rank=32)
        nn.init.normal_(layer.lora_B.weight, std=0.05)
        return layer

    up, down = projection(width, inner), projection(inner, width)
    x = torch.randn(
        1, rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    params = (
        x,
        *(p for p in nn.ModuleList([up, down]).parameters() if p.requires_grad),
    )
    expected = down(up(x).relu().square())
    grads = torch.autograd.grad(expected, params, dy)
    saved = []

    def record(value: Tensor) -> Tensor:
        saved.append((value.shape, value.dtype))
        return value

    for dtype in (DType.BF16, DType.MXFP8):
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            out = relu2_mlp(x, up, down, save_preactivation=dtype)
        # One activation-wide tensor survives: a byte per value when compressed.
        wide = [shape for shape, _ in saved if shape == (rows, inner)]
        assert len(wide) == 1
        if dtype == DType.MXFP8:
            assert ((rows, inner), torch.float8_e4m3fn) in saved
            assert ((rows, inner // 32), torch.uint8) in saved
        _close(out, expected, 0.01)
        actual = torch.autograd.grad(out, params, dy)
        for got, ref in zip(actual, grads, strict=True):
            _close(got, ref, 0.015 if dtype == DType.BF16 else 0.065)


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("rank", [8, 12])
def test_grouped_relu2_matches_autograd_across_empty_groups(rank: int) -> None:
    torch.manual_seed(37)
    width, groups = 96, 5
    ends = torch.tensor(
        [70_000, 70_000, 70_033, 70_040, 70_041], device="cuda", dtype=torch.int32
    )
    rows = int(ends[-1])
    # More rows than one CUDA grid dimension can address.
    assert rows > 65_535
    pre = torch.randn(
        rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    down_a = torch.randn(groups, rank, width, device="cuda", requires_grad=True)
    dy = torch.randn_like(pre)
    dlow = torch.randn(rows, rank, device="cuda", dtype=torch.bfloat16)

    expected_act = pre.relu().square()
    expected_low = grouped_linear(expected_act, down_a, ends)
    grads = torch.autograd.grad((expected_act, expected_low), (pre, down_a), (dy, dlow))
    for dtype in (DType.BF16, DType.MXFP8):
        act, low = relu2(pre, dtype, down_a=down_a, ends=ends)
        assert low is not None and low.shape == (rows, rank)
        torch.testing.assert_close(act, expected_act, rtol=0, atol=0)
        _close(low, expected_low, 0.01)
        actual = torch.autograd.grad((act, low), (pre, down_a), (dy, dlow))
        for got, ref in zip(actual, grads, strict=True):
            _close(got, ref, 0.015 if dtype == DType.BF16 else 0.065)


@pytest.mark.gpu(sm_min=90)
def test_relu2_without_adapter_saves_rectified_bytes() -> None:
    torch.manual_seed(41)
    pre = torch.randn(64, 160, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(pre)
    (expected,) = torch.autograd.grad(pre.relu().square(), pre, dy)
    act, low = relu2(pre, DType.MXFP8)
    assert low is None
    (actual,) = torch.autograd.grad(act, pre, dy)
    # Negative inputs are exactly zero in both the save and its adjoint.
    assert not actual[pre <= 0].any()
    _close(actual, expected, 0.065)
    with pytest.raises(ValueError, match="divisible by 32"):
        relu2(pre[:, :48].contiguous(), DType.MXFP8)


@pytest.mark.gpu
def test_mxfp8_request_keeps_bf16_without_whole_blocks_or_e4m3_stores() -> None:
    torch.manual_seed(43)
    up, down = (
        nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        for k, n in ((64, 96), (96, 64))
    )
    x = torch.randn(1, 33, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pre = up(x).flatten(0, 1)
    native = torch.cuda.get_device_capability()[0] >= 9
    compressed = DType.MXFP8 if native else DType.BF16
    assert saved_preactivation(pre, DType.MXFP8) == compressed
    assert saved_preactivation(pre[:, :48], DType.MXFP8) == DType.BF16
    assert saved_preactivation(pre, None) == DType.BF16
    # Older GPUs cannot compile the E4M3 store. The request must still train.
    dy = torch.randn_like(x)
    (expected,) = torch.autograd.grad(down(up(x).relu().square()), x, dy)
    out = relu2_mlp(x, up, down, save_preactivation=DType.MXFP8)
    (actual,) = torch.autograd.grad(out, x, dy)
    _close(actual, expected, 0.065 if native else 0.015)
