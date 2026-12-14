from __future__ import annotations

import torch

from .vision import _grid, _patches


def test_image_grid_and_patch_order() -> None:
    config = dict(
        patch_size=14, downsample_ratio=3, min_pixels=544**2, max_image_tokens=1024
    )
    # The released processor budgets one newline per merged row and two delimiters.
    assert _grid(91, 260, config) == (23, 66)
    assert _grid(1500, 4200, config) == (54, 151)
    assert _grid(3000, 3000, config) == (93, 93)
    rgb = torch.zeros(3, 560, 560, dtype=torch.uint8)
    rgb[1, 14 + 3, 28 + 4] = 255
    patches = _patches(rgb, config)
    assert patches.shape == (40, 40, 3 * 14**2)
    assert patches[1, 2, 14**2 + 3 * 14 + 4] == 1
    assert torch.count_nonzero(patches + 1) == 1
