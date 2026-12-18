"""Check peer scatter GEMM semantics on both expert-weight orientations."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize(
    "transpose,with_bias,with_residual",
    [
        (False, False, False),
        (True, False, False),
        (False, True, True),
        (True, False, True),
    ],
)
def test_scatter_project_empty_experts_padding_and_nonlocal_slots(
    transpose: bool,
    with_bias: bool,
    with_residual: bool,
) -> None:
    pytest.importorskip("quack")
    from quack.gemm_config import default_config

    from loom.kernels.moe.cute_mlp import _project
    from loom.kernels.moe.peer.scatter_gemm import scatter_bf16

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(767)
    m, n, k, e = 263, 376, 256, 4
    rows = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    w = (
        torch.randn(e, k, n, device=device, dtype=rows.dtype).mT
        if transpose
        else torch.randn(e, n, k, device=device, dtype=rows.dtype)
    )
    cu = torch.tensor([0, 0, 13, 13, m], device=device, dtype=torch.int32)
    capacity = 2 * m + 127
    slots = torch.randperm(capacity, device=device, dtype=torch.int32)[:m].contiguous()
    slots[::7] = -1
    out = torch.full((capacity, n), -17.0, device=device, dtype=rows.dtype)
    expected = out.clone()
    bias = torch.randn(e, n, device=device, dtype=rows.dtype) if with_bias else None
    residual = (
        torch.randn(m, n, device=device, dtype=rows.dtype) if with_residual else None
    )
    ref = _project(rows, w.mT, cu, default_config(device))
    if bias is not None:
        ref = ref + bias.repeat_interleave(cu.diff(), dim=0, output_size=m)
    if residual is not None:
        ref = ref + residual
    valid = slots >= 0
    expected[slots[valid].long()] = ref[valid]
    scatter_bf16(rows, cu, w, slots, out, residual, bias)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(("rows", "hidden"), [(271, 96), (32769, 384)])
def test_mxfp8_input_grad_scatter_skips_padding_and_preserves_unused_slots(
    rows: int, hidden: int
) -> None:
    from loom.kernels.moe.peer.mxfp8_scatter import scatter_input_grad
    from loom.kernels.moe.weights.blockscaled import NativeNVFP4Weight, _project
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    torch.manual_seed(18469)
    device = torch.device("cuda", torch.cuda.current_device())
    # Cover small partial tiles and the 192-column input-gradient tile.
    width, experts = 160, 4
    grad = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 0, 59, 199, rows], device=device, dtype=torch.int32)
    base = torch.randn(experts, width, hidden, device=device, dtype=grad.dtype)
    bank = NativeNVFP4Weight.prepare(
        InklingPackedWeight.quantize(base, "nvfp4"), adjoint_mode="dynamic-rne"
    )
    capacity = 3 * rows + 7
    slots = torch.randperm(capacity, device=device, dtype=torch.int32)[
        :rows
    ].contiguous()
    slots[3::5] = -1
    valid = slots >= 0
    out = torch.full((capacity, hidden), 42.0, device=device, dtype=grad.dtype)
    expected = out.clone()
    expected[slots[valid].long()] = _project(grad, cu, bank.materialize_adjoint())[
        valid
    ]
    scatter_input_grad(grad, cu, bank, slots, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_down_scatter_replay_and_weighted_adjoint() -> None:
    from unittest.mock import Mock

    from loom.kernels.moe.peer.blockscaled_scatter import (
        scatter_down,
        scatter_packed_down,
    )
    from loom.kernels.moe.peer.mxfp8_gather import gather_down_grad
    from loom.kernels.moe.peer.mxfp8_scatter import scatter_input_grad
    from loom.kernels.moe.peer.nvlink import PeerPlan
    from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight, _project
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    torch.manual_seed(721)
    m, n, k, e, topk = 263, 160, 352, 4, 3
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(e, n, k, device=x.device, dtype=x.dtype) * k**-0.5
    bank = NativeMXFP8Weight.prepare(InklingPackedWeight.quantize(w, "mxfp8"))
    cu = torch.tensor([0, 0, 59, 199, m], device=x.device, dtype=torch.int32)
    capacity = topk * m
    slots = torch.randperm(capacity, device=x.device, dtype=torch.int32)[:m]
    slots[::7] = -1
    valid = slots >= 0
    bias = torch.randn(e, n, device=x.device, dtype=x.dtype)
    residual = torch.randn(m, n, device=x.device, dtype=x.dtype)
    out = x.new_full((capacity, n), -17)
    packed = scatter_down(x, cu, bank, slots, out, residual, bias=bias)
    assert packed is not None
    expected = (
        bank.project(x, cu)
        + bias.repeat_interleave(cu.diff(), 0, output_size=m)
        + residual
    )
    replay = torch.empty_like(expected)
    scatter_packed_down(packed, cu, bank, None, replay, residual, bias)
    assert torch.equal(replay, expected)
    assert torch.equal(out[slots[valid]], expected[valid])

    grad = torch.randn(m, n, device=x.device, dtype=x.dtype)
    weights = torch.rand(capacity, device=x.device, dtype=torch.float32)
    route = Mock(
        spec=PeerPlan,
        pointers=torch.tensor([grad.data_ptr()], device=x.device),
        weight_pointers=torch.tensor([weights.data_ptr()], device=x.device),
    )
    dx, dy = gather_down_grad(slots.long(), cu, bank, route, topk)
    expected_dy = (grad[slots // topk] * weights[slots, None]).to(x.dtype)
    expected_dy[~valid] = 0
    assert torch.equal(dy, expected_dy)
    assert torch.equal(dx, _project(dy, cu, bank.materialize_adjoint()))
    peer = x.new_full((capacity, k), -17)
    scatter_input_grad(dy, cu, bank, slots, peer)
    assert torch.equal(peer[slots[valid]], dx[valid])
