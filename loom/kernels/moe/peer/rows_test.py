import pytest
import torch

from loom.numerics import DType


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("width", [32, 352, 4128])
def test_nvfp4_peer_record_matches_local_cast(width: int) -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.blockscaled_cast import cast_nvfp4_rows
    from loom.kernels.moe.peer.rows import pack_source_rows

    rng = torch.Generator(device="cuda").manual_seed(734)
    x = torch.randn((9, width), dtype=torch.bfloat16, device="cuda", generator=rng)
    x[0].zero_()
    x[1] = x.new_tensor([0.25, -0.75, 1.75, -3.5, 5, -6, 0, -0.0]).repeat(width // 8)
    cu = torch.tensor([0, len(x)], dtype=torch.int32, device=x.device)
    codes, scales, outer = cast_nvfp4_rows(x, cu, None)
    scales = unpack_scale_blocked_to_2d(scales, len(x), width // 16)[0]
    records = pack_source_rows(x, DType.NVFP4)
    assert torch.equal(records[:, : width // 2], codes.view(torch.uint8))
    assert torch.equal(
        records[:, width // 2 : width // 2 + width // 16], scales.view(torch.uint8)
    )
    assert torch.equal(records[:, -4:], outer[:, None].view(torch.uint8))
