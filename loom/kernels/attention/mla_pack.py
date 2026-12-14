"""Assemble dense MLA keys and the matching projection gradient."""

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor

from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.triton_utils import next_power_of_2


@triton.jit
def _pack_mla_kv(
    X: tl.tensor,
    Tail: tl.tensor,
    Out: tl.tensor,
    Values: tl.tensor | None,
    H: tl.constexpr,
    STRIDE: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    SHARED: tl.constexpr,
) -> None:
    # One token per program. Long CP prefixes exceed 2**31 elements.
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, next_power_of_2(H))[:, None]
    row = token * H + head
    d = tl.arange(0, next_power_of_2(D))[None, :]
    r = tl.arange(0, next_power_of_2(R))[None, :]
    valid = (head < H) & (d < D)
    tl.store(Out + row * (D + R) + d, tl.load(X + row * STRIDE + d, valid), valid)
    tail_mask = (head < H) & (r < R)
    if SHARED:
        tail = tl.load(Tail + token * R + r, r < R)
    else:
        tail = tl.load(Tail + row * R + r, tail_mask)
    tl.store(Out + row * (D + R) + D + r, tail, tail_mask)
    if Values is not None:
        V: tl.constexpr = STRIDE - D
        v = tl.arange(0, next_power_of_2(V))[None, :]
        mask = (head < H) & (v < V)
        value = tl.load(X + row * STRIDE + D + v, mask)
        tl.store(Values + row * V + v, value, mask)


def _pack(x: Tensor, tail: Tensor, width: int, values: Tensor | None = None) -> Tensor:
    b, t, h, stride = x.shape
    r = tail.size(-1)
    out = x.new_empty((b, t, h, width + r))
    _pack_mla_kv[(b * t,)](
        x.contiguous(),
        tail.contiguous(),
        out,
        values,
        h,
        stride,
        width,
        r,
        tail.size(2) == 1,
    )
    return out


class _PackContext(FunctionCtx):
    width: int


class _PackMLA(Function):
    @staticmethod
    def forward(
        ctx: _PackContext, kv: Tensor, extra: Tensor, width: int, save_values: bool
    ) -> tuple[Tensor, Tensor]:
        ctx.width = width
        v = kv[..., width:]
        if save_values:
            # A view would pin the original K channels for the entire forward.
            v = kv.new_empty(v.shape)
            return _pack(kv, extra, width, v), v
        return _pack(kv, extra, width), v

    @staticmethod
    def backward(
        ctx: _PackContext, dk: Tensor, dv: Tensor
    ) -> tuple[Tensor, Tensor, None, None]:
        # Keep the same reduction order as expand() backward for the shared tail.
        return (
            _pack(dk, dv, ctx.width),
            dk[..., ctx.width :].sum(2, keepdim=True),
            None,
            None,
        )


def pack_mla_kv(
    kv: Tensor, extra: Tensor, width: int, *, save_values: bool = False
) -> tuple[Tensor, Tensor]:
    """Append the shared rotary key to K, optionally giving V its own storage."""
    if (
        kv.ndim != 4
        or extra.ndim != 4
        or extra.shape[:3] != (*kv.shape[:2], 1)
        or not 0 < width < kv.size(-1)
        or not extra.size(-1)
        or kv.device != extra.device
        or kv.dtype != extra.dtype
    ):
        raise ValueError(
            "Expected MLA projections [B,T,H,D+V] and a shared key [B,T,1,R]"
        )
    return _PackMLA.apply(kv, extra, width, save_values)
