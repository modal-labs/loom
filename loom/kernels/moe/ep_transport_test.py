import pytest
import torch


@pytest.mark.gpu(sm_min=89)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 17, 4608])
def test_wire_bytes_scales_padding_and_roundtrip(
    width: int, dtype: torch.dtype
) -> None:
    from loom.kernels.moe.ep_transport import decode_rows, encode_rows

    torch.manual_seed(73)
    # A column-strided source exercises matrices taken from larger buffers.
    x = torch.randn(4, 2 * width, device="cuda", dtype=dtype)[:, 1::2]
    x[0] = 0
    x[1] *= 0.001
    x[3] *= 268.0

    wire = encode_rows(x)
    pitch = ((width + 3) // 4) * 4 + 4
    assert wire.shape == (4, pitch)
    assert wire.dtype == torch.uint8 and wire.is_contiguous()
    x32 = x.float()
    max_abs = x32.abs().amax(dim=1, keepdim=True)
    # CUDA eager division by a Python scalar can multiply by a rounded
    # reciprocal. The wire stores the correctly rounded FP32 scale.
    scales = torch.where(max_abs > 0, (max_abs.double() / 448.0).float(), 1.0)
    codes = (x32 / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(wire[:, -4:].view(torch.float32), scales, rtol=0, atol=0)
    assert torch.equal(wire[:, :width], codes.view(torch.uint8))
    assert torch.count_nonzero(wire[:, width:-4]) == 0

    expected = (codes.float() * scales).to(dtype)
    torch.testing.assert_close(
        decode_rows(wire, width, dtype), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        decode_rows(wire, width, torch.float32), codes.float() * scales
    )


@pytest.mark.gpu(sm_min=89)
def test_moved_rows_and_unaligned_wire() -> None:
    from loom.kernels.moe.ep_transport import decode_rows, encode_rows

    x = torch.tensor([[448.0, 1.0625, -0.0], [0.5, -0.5, 0], [2, 3, 4]], device="cuda")
    wire = encode_rows(x)
    # A pitch-wide, contiguous view can have an unaligned base address, and
    # a row-selected view can have a stride larger than its wire pitch.
    unaligned = torch.empty(wire.numel() + 1, device="cuda", dtype=torch.uint8)[
        1:
    ].view_as(wire)
    unaligned.copy_(wire)
    out = decode_rows(unaligned[::2], 3, torch.float32)
    assert torch.equal(out, decode_rows(wire, 3, torch.float32)[::2])
    assert torch.equal(
        decode_rows(unaligned, 3, torch.float32), decode_rows(wire, 3, torch.float32)
    )
    # 1.0625 is halfway between 1 and 1.125, and rounds to even.
    assert wire[0, :3].tolist() == [0x7E, 0x38, 0x80]


@pytest.mark.gpu(sm_min=89)
def test_empty_rows_and_nonfinite_policy() -> None:
    from loom.kernels.moe.ep_transport import decode_rows, encode_rows

    empty = torch.empty(0, 5, device="cuda", dtype=torch.bfloat16)
    assert encode_rows(empty).shape == (0, 12)
    assert decode_rows(encode_rows(empty), 5, empty.dtype).shape == (0, 5)
    x = torch.tensor(
        [[448.0, float("nan"), float("inf"), -float("inf")], [0.0, -0.0, 0.0, 0.0]],
        device="cuda",
    )
    wire = encode_rows(x)
    assert wire.tolist()[0][:4] == [0x7E, 0x7F, 0x7F, 0x7F]
    assert wire[:, -4:].view(torch.float32).flatten().tolist() == [1.0, 1.0]
    result = decode_rows(wire, 4, torch.float32)
    assert result[0, 0].item() == 448 and result[0, 1:].isnan().all()
    assert result[1].count_nonzero() == 0


@pytest.mark.gpu(sm_min=89)
def test_extreme_finite_scales() -> None:
    from loom.kernels.moe.ep_transport import decode_rows, encode_rows

    tiny = torch.finfo(torch.float32).tiny
    max_float = torch.finfo(torch.float32).max
    x = torch.tensor([[tiny, -tiny], [max_float, -max_float]], device="cuda")
    wire = encode_rows(x)
    assert wire[0, -4:].view(torch.float32).item() == tiny
    assert wire[1, :2].tolist() == [0x7E, 0xFE]
    result = decode_rows(wire, 2, torch.float32)
    assert result.isfinite().all()
    torch.testing.assert_close(result, x, rtol=2e-7, atol=0)


def test_invalid_input_rejected_before_launch() -> None:
    pytest.importorskip("triton")
    from loom.kernels.moe.ep_transport import decode_rows, encode_rows

    with pytest.raises(ValueError, match="2D BF16 or FP32"):
        encode_rows(torch.ones(4))
    with pytest.raises(ValueError, match="2D BF16 or FP32"):
        encode_rows(torch.ones(2, 4, dtype=torch.float16))
    with pytest.raises(ValueError, match="positive"):
        encode_rows(torch.empty(2, 0))
    with pytest.raises(ValueError, match="uint8 wire tensor with pitch 12"):
        decode_rows(torch.empty(3, 11, dtype=torch.uint8), 5, torch.float32)
    with pytest.raises(ValueError, match="uint8"):
        decode_rows(torch.empty(3, 12), 5, torch.float32)
    with pytest.raises(ValueError, match="decoded dtype"):
        decode_rows(torch.empty(3, 12, dtype=torch.uint8), 5, torch.float16)
    with pytest.raises(ValueError, match="CUDA SM89"):
        encode_rows(torch.ones(2, 4))
