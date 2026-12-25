from __future__ import annotations

import pytest
import torch

from .loader import checkpoint_weight


def bytes_tensor(data: str, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    return torch.tensor(list(bytes.fromhex(data)), dtype=torch.uint8).view(dtype)


# First 32 K values of w13_weight[0, 0] in layers 0 and 40 of
# thinkingmachines/Inkling-2-Small revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c.
# The sidecars, including the expert amax, are unmodified (Apache-2.0, see NOTICE).
def test_nvfp4_checkpoint_bytes() -> None:
    values = bytes_tensor("e464866e9fbb35b147d0c04ef2524556").reshape(1, 1, -1)
    scales = bytes_tensor("7171", torch.float8_e4m3fn).reshape(1, 1, 2)
    bank = checkpoint_weight(
        "nvfp4",
        values,
        scales,
        amax=bytes_tensor("9163a63d", torch.float32),
        outer_scale_denominator=torch.tensor([2688.0]),
    )
    # E4M3 byte 0x71 decodes to 144, before the per-expert multiplier.
    e2m1 = [
        2,
        -4,
        2,
        4,
        4,
        -0.0,
        -4,
        4,
        -6,
        -0.5,
        -1.5,
        -1.5,
        3,
        1.5,
        0.5,
        -1.5,
        6,
        2,
        0,
        -3,
        0,
        -2,
        -4,
        2,
        1,
        -6,
        1,
        3,
        3,
        2,
        4,
        3,
    ]
    expected = torch.tensor(e2m1) * 144 * (0.08124459534883499 / 2688)
    actual = bank.dequantize().flatten()
    assert torch.equal(actual.view(torch.int16), expected.bfloat16().view(torch.int16))
    assert bank.storage_bytes == 22


def test_mxfp8_checkpoint_bytes() -> None:
    values = bytes_tensor(
        "6677717769e96b75faedf8e579eb76f5edfafa6cf3faebf175fa7ae67179687d",
        torch.float8_e4m3fn,
    ).reshape(1, 1, 32)
    bank = checkpoint_weight("mxfp8", values, bytes_tensor("71").reshape(1, 1, 1))
    # UE8M0 byte 113 has exponent -14. All 32 values are normal E4M3.
    expected = (
        torch.tensor(
            [
                56,
                240,
                144,
                240,
                72,
                -72,
                88,
                208,
                -320,
                -104,
                -256,
                -52,
                288,
                -88,
                224,
                -208,
                -104,
                -320,
                -320,
                96,
                -176,
                -320,
                -88,
                -144,
                208,
                -320,
                320,
                -56,
                144,
                288,
                64,
                416,
            ]
        )
        * 2.0**-14
    )
    assert torch.equal(bank.dequantize().flatten(), expected)
    assert bank.storage_bytes == 33


def test_checkpoint_rejects_incorrect_layout_and_missing_sidecars() -> None:
    with pytest.raises(ValueError, match="requires checkpoint"):
        checkpoint_weight(
            "nvfp4",
            torch.zeros(1, 2, 8, dtype=torch.uint8),
            torch.zeros(1, 2, 1, dtype=torch.float8_e4m3fn),
        )
    with pytest.raises(ValueError, match="expects"):
        checkpoint_weight(
            "mxfp8",
            torch.zeros(2, 32, 32).to(torch.float8_e4m3fn),
            torch.zeros(2, 1, 1, dtype=torch.uint8),
        )
