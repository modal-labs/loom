"""Still-image conventions shared by Kimi K2.6 and K3."""

from __future__ import annotations

import torch

from .vision import _preprocess, _rotary


def test_moonvit_patch_grid_and_rotary_order() -> None:
    config = {
        "patch_size": 14,
        "merge_kernel_size": 2,
        "patch_limit_on_one_side": 512,
        "in_patch_limit": 16384,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
    }
    image = torch.zeros(4, 18, 31, dtype=torch.uint8)
    image[0] = 255
    image[3, 1, 3] = 255
    k2 = _preprocess(image, config)
    k3_config = dict(
        config,
        transparent_bg_config={
            "chessboard_square_size": 8,
            "chessboard_white_value": 255,
            "chessboard_gray_value": 180,
        },
    )
    k3 = _preprocess(image, k3_config)
    assert k2.shape == k3.shape == (3, 28, 56)
    assert k2[:, 0, 0].tolist() == k3[:, 1, 3].tolist() == [1, -1, -1]
    assert k3[:, 0, 0].tolist() == [1, 1, 1]
    torch.testing.assert_close(k3[:, 0, 8], torch.full((3,), 180 / 127.5 - 1))
    assert (k3[:, 18:, :] == -1).all() and (k3[:, :, 31:] == -1).all()

    # Transparent red around the opaque pixel must not tint a resized image.
    shrink = dict(k3_config, patch_limit_on_one_side=2)
    clear = image.clone()
    clear[:3, image[3] == 0] = 0
    torch.testing.assert_close(_preprocess(image, shrink), _preprocess(clear, shrink))

    # The patch at (x=2, y=1) in this image is row 6 of the 2×4 grid.
    phase = _rotary(2, 4, 8, torch.device("cpu"))
    torch.testing.assert_close(phase[6].angle(), torch.tensor([2, 1, 0.02, 0.01]))
