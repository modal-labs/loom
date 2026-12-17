"""Expert and adapter order in the packed replica exchange."""

from __future__ import annotations

import pytest
import torch

from .replicas import _pack_lora, _unpack_lora


@pytest.mark.parametrize("shared_outer", [True, False])
@pytest.mark.parametrize("mixed", [True, False])
def test_lora_replicas(shared_outer: bool, mixed: bool) -> None:
    e, h, i, r = 3, 7, 5, 2
    outer = () if shared_outer else (e,)
    adapters = (2,) if mixed else ()
    shapes = (
        (*outer, r, h),
        (e, i, r),
        (*outer, r, h),
        (e, i, r),
        (e, r, i),
        (*outer, h, r),
    )
    factors = tuple(
        torch.randn(*adapters, *shape, requires_grad=True) for shape in shapes
    )
    packed = _pack_lora(factors)
    assert packed.size(0) == e
    # Distinguish the home and guest halves and exercise the adjoint of packing.
    merged = _unpack_lora(factors, torch.cat((packed, packed.flip(0))))
    upstream = tuple(torch.randn_like(x) for x in merged)
    grads = torch.autograd.grad(merged, factors, upstream)
    for shape, x, y, dy, dx in zip(
        shapes, factors, merged, upstream, grads, strict=True
    ):
        if len(shape) == 2:
            assert y is x
            assert torch.equal(dx, dy)
        else:
            assert torch.equal(y, torch.cat((x, x.flip(-3)), dim=-3))
            home, guest = dy.chunk(2, dim=-3)
            assert torch.equal(dx, home + guest.flip(-3))
