"""Check routed MXFP8 codes and scales against independent per-token casts."""

from __future__ import annotations

import pytest
import torch
from torch.nn.functional import pad


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_cast_is_invariant_to_routed_row_order() -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    torch.manual_seed(311)
    # Each warp revisits a busy expert after 512 rows. The preceding row's
    # partial GPT-OSS K tile must not affect the next row's scale reduction.
    lengths = [2048, 1024, 600, 300, 64, 40, 19, 1]
    x = torch.randn(sum(lengths), 2880, device="cuda", dtype=torch.bfloat16)
    cu = pad(
        torch.tensor(lengths, device=x.device).cumsum(0, dtype=torch.int32), (1, 0)
    )
    reference = InklingPackedWeight.quantize(x[None], "mxfp8")
    codes = pad(reference.values[0].view(torch.uint8), (0, 64))
    scales = pad(reference.block_scales[0], (0, 2))

    # Each expert starts at a fresh 128-row scale tile.
    rows = torch.arange(len(x), device=x.device)
    experts = torch.searchsorted(cu[1:], rows, right=True)
    physical = rows + experts * 128 - cu[experts] % 128
    for order, width in ((rows, 2944), (rows.flip(0), 2944), (rows, 2880)):
        q, sf = cast_mxfp8_rows(x[order], cu, padded_width=width)
        unpacked = unpack_scale_blocked_to_2d(
            sf.view(torch.uint8), sf.size(1) * 128, 92
        )
        assert torch.equal(unpacked[0, physical], scales[order])
        assert torch.equal(q.view(torch.uint8), codes[order, :width])
