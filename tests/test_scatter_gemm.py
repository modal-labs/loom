"""Check scatter4 GEMM semantics on both expert-weight orientations."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell TMA scatter4",
)


@pytest.mark.parametrize("transpose", [False, True])
def test_scatter_project_empty_experts_padding_and_nonlocal_slots(transpose):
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
