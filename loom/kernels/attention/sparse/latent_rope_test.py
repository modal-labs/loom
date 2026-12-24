from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.numerics import DType

from .latent_rope import latent_rope


@pytest.mark.gpu(sm=(100, 103))
def test_latent_rope_storage_and_gradient() -> None:
    torch.manual_seed(87)
    with torch.device("cuda"):
        phase = torch.randn(13, 32)
        table = torch.polar(torch.ones_like(phase), phase)
        x = torch.randn(13, 3, 128, dtype=torch.bfloat16)
        x[0].zero_()
        # NVFP4 tie at 2.5 with a non-power-of-two scale of 0.46875.
        x[1, 0, :16] = 2.8125
        x[1, 0, 0] = 1.171875
        x.requires_grad_()
        dy = torch.randn_like(x)
        # Put even E2M1 codes first so argmin breaks ties toward them.
        codes = torch.tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])

    def rotate(z: Tensor, inverse: bool) -> Tensor:
        tail = torch.view_as_complex(z[..., -64:].float().unflatten(-1, (-1, 2)))
        tail = tail * (table.conj() if inverse else table)[:, None]
        return torch.cat((z[..., :-64], torch.view_as_real(tail).flatten(-2).to(z)), -1)

    for fmt in (DType.BF16, DType.MXFP8, DType.MXFP4, DType.NVFP4):
        inverse = fmt == DType.MXFP8
        out = latent_rope(
            x, torch.view_as_real(table).flatten(-2), inverse=inverse, format=fmt
        )
        (dx,) = torch.autograd.grad(out, x, dy)
        assert torch.equal(dx, rotate(dy, not inverse))
        expected = rotate(x.detach(), inverse)
        if fmt != DType.BF16:
            groups = expected.float().view(-1, 16 if fmt == DType.NVFP4 else 32)
            peak = groups.abs().amax(-1, keepdim=True)
            if fmt == DType.NVFP4:
                scale = (peak / 6).clamp_min(2**-9).to(torch.float8_e4m3fn).float()
            else:
                maximum = 448 if fmt == DType.MXFP8 else 6
                scale = (peak.clamp_min(1e-4) / maximum).log2().ceil().exp2()
            scaled = groups / scale
            if fmt == DType.MXFP8:
                rounded = scaled.to(torch.float8_e4m3fn).float()
            else:
                nearest = (scaled.abs()[..., None] - codes).abs().argmin(-1)
                rounded = scaled.sign() * codes[nearest]
            expected = (rounded * scale).view_as(x).to(x)
        assert torch.equal(out, expected)


@pytest.mark.gpu(sm=(100, 103))
def test_bf16_rotary_table_rounding() -> None:
    torch.manual_seed(25)
    x = torch.randn(27, 8, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    phase = torch.randn(27, 32, device=x.device)
    table = torch.stack((phase.cos(), phase.sin()), -1).bfloat16().flatten(1)

    def rotate(z: Tensor, inverse: bool) -> Tensor:
        a, b = z[..., ::2], z[..., 1::2]
        c, s = table[:, None, ::2], table[:, None, 1::2]
        if inverse:
            s = -s
        even = a.float() * c.float() - (b * s).float()
        odd = a.float() * s.float() + (b * c).float()
        return torch.stack((even, odd), -1).flatten(-2).bfloat16()

    y = latent_rope(x, table)
    (dx,) = torch.autograd.grad(y, x, dy)
    assert torch.equal(y, rotate(x, False))
    assert torch.equal(dx, rotate(dy, True))
