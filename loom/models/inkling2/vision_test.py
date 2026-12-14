import torch

from .vision import _patches, _phase


def test_padded_inkling_image_grid() -> None:
    # Two 40×40 tiles. The blue pixel is in the second tile, under a
    # fully opaque mask. Transparent pixels expose the checkerboard.
    rgba = torch.zeros(4, 19, 41, dtype=torch.uint8)
    rgba[2:, 0, 40] = 255
    patches = _patches(rgba, patch=20, merge=2).view(2, 4, 20, 20, 3)
    assert patches[0, 0, 0, 0].mean() > patches[0, 0, 0, 8].mean()
    assert patches[0, 2, 0, 0].argmax() == 2
    assert patches[1].max() < -0.99

    # CLS is fixed. A step right changes only horizontal frequency pairs.
    phase = _phase(2, 4, 64, patches.device)
    torch.testing.assert_close(phase[0], torch.ones_like(phase[0]))
    torch.testing.assert_close(phase[1, 16:], phase[2, 16:])
    torch.testing.assert_close(phase[1, :16], phase[5, :16])
    assert not torch.equal(phase[1], phase[2])
