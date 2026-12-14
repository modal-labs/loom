from pathlib import Path

import puhu
import torch

from examples.image_sft import _pixels
from loom.models.qwen3_5.vision import image_patches


def test_image_patches_group_neighbors_before_merging(tmp_path: Path) -> None:
    # Two 2×2 groups of patches, black on the left and red on the right.
    image = puhu.new("RGB", (8, 4), (0, 0, 0))
    image.paste((255, 0, 0), (4, 0, 8, 4))
    path = tmp_path / "groups.png"
    image.save(path)
    patches, grid = image_patches(
        _pixels(path),
        {
            "patch_size": 2,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "size": {"shortest_edge": 32, "longest_edge": 32},
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
        },
    )
    assert grid.tolist() == [[1, 2, 4]]
    expected = torch.full((8, 3, 2, 2, 2), -1.0)
    expected[4:, 0] = 1
    torch.testing.assert_close(patches, expected.flatten(1))
