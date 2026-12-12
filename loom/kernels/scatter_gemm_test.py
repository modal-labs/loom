"""Check scatter4 GEMM semantics on both expert-weight orientations."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell TMA scatter4",
)


@pytest.mark.parametrize("transpose", [False, True])
def test_scatter_project_empty_experts_padding_and_nonlocal_slots(
    transpose: bool,
) -> None:
    pytest.importorskip("quack")
    from loom.kernels.cute_moe import _config, _project
    from loom.kernels.scatter_gemm import scatter_project

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(767)
    m, n, k, e = 263, 384, 256, 4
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
    ref = _project(rows, w.mT, cu, _config(device, 256, 256, 2, 1))
    valid = slots >= 0
    expected[slots[valid].long()] = ref[valid]
    scatter_project(rows, w, cu, slots, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "hidden"), [(271, 96), (32769, 384)])
def test_mxfp8_input_grad_scatter_skips_padding_and_preserves_unused_slots(
    rows: int, hidden: int
) -> None:
    from loom.kernels.blockscaled_moe import NativeNVFP4Weight, _project
    from loom.kernels.inkling_quant import InklingPackedWeight
    from loom.kernels.mxfp8_peer_scatter import scatter_input_grad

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
