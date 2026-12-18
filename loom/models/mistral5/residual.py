"""Three-stream residuals with frozen per-stream gains."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from loom.kernels.autograd import Function, FunctionCtx


@triton.jit
def _mix(
    X: tl.tensor,
    Y: tl.tensor,
    Logits: tl.tensor,
    Retention: tl.tensor,
    Streams: tl.tensor,
    Extra: tl.tensor,
    WIDTH: tl.constexpr,
    EXPAND: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # The adjoint of a weighted read broadcasts to all streams. The adjoint
    # of a write reduces them, also returning the retained stream gradients.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    narrow = row * WIDTH + cols
    if EXPAND:
        x = tl.load(X + narrow, mask, 0).to(tl.float32)
        if Extra is not None:
            x += tl.load(Extra + narrow, mask, 0).to(tl.float32)
    else:
        acc = tl.full((BLOCK,), 0, tl.float32)
    for i in tl.static_range(3):
        wide = (3 * row + i) * WIDTH + cols
        gain = tl.sigmoid(tl.load(Logits + i).to(tl.float32))
        if Retention is not None:
            gain *= 2.0
            keep = 1.0 - 0.1 * tl.sigmoid(-tl.load(Retention + i).to(tl.float32))
        else:
            gain = gain.to(X.dtype.element_ty).to(tl.float32)
        if EXPAND:
            if Retention is not None:
                stream = tl.load(Streams + wide, mask, 0).to(tl.float32)
                y = tl.fma(x, gain, stream * keep)
            else:
                y = x * gain
            tl.store(Y + wide, y, mask)
        else:
            dy = tl.load(X + wide, mask, 0).to(tl.float32)
            if Retention is not None:
                tl.store(Streams + wide, dy * keep, mask)
            acc += dy * gain
    if not EXPAND:
        tl.store(Y + narrow, acc, mask)


def _run(
    x: Tensor,
    logits: Tensor,
    expand: bool,
    retention: Tensor | None = None,
    streams: Tensor | None = None,
    extra: Tensor | None = None,
) -> Tensor:
    width = x.size(-1)
    shape = (*x.shape[:-1], 3, width) if expand else (*x.shape[:-2], width)
    out = x.new_empty(shape)
    rows = (x if expand else out).numel() // width
    _mix[(rows, triton.cdiv(width, 1024))](
        x.contiguous(), out, logits, retention, streams, extra, width, expand, 1024
    )
    return out


class _Read(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, logits: Tensor) -> Tensor:
        ctx.save_for_backward(logits)
        return _run(x, logits, False)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, None]:
        (logits,) = ctx.saved_tensors
        return _run(grad, logits, True), None


class _Write(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: Tensor,
        update: Tensor,
        logits: Tensor,
        retention: Tensor,
        extra: Tensor | None,
    ) -> Tensor:
        ctx.save_for_backward(logits, retention)
        return _run(
            update,
            logits,
            True,
            retention,
            x.contiguous(),
            extra.contiguous() if extra is not None else None,
        )

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad: Tensor
    ) -> tuple[Tensor, Tensor, None, None, Tensor | None]:
        logits, retention = ctx.saved_tensors
        dx = grad.new_empty(grad.shape)
        du = _run(grad, logits, False, retention, dx)
        return dx, du, None, None, du if ctx.needs_input_grad[4] else None


class Readout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(3), requires_grad=False)

    def forward(self, streams: Tensor) -> Tensor:
        if streams.is_cuda and not self.read_logit.requires_grad:
            return _Read.apply(streams, self.read_logit)
        weights = self.read_logit.float().sigmoid().to(streams.dtype)
        return (streams.float() * weights[:, None]).sum(-2).to(streams.dtype)


class Connection(Readout):
    def __init__(self) -> None:
        super().__init__()
        self.write_logit = nn.Parameter(torch.zeros(3), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(3), requires_grad=False)

    def write(
        self, streams: Tensor, update: Tensor, extra: Tensor | None = None
    ) -> Tensor:
        if streams.is_cuda and not (
            self.write_logit.requires_grad or self.retention_logit.requires_grad
        ):
            return _Write.apply(
                streams, update, self.write_logit, self.retention_logit, extra
            )
        if extra is not None:
            update = update.float() + extra.float()
        retention = 1 - 0.1 * (-self.retention_logit.float()).sigmoid()
        write = 2 * self.write_logit.float().sigmoid()
        return torch.addcmul(
            streams.float() * retention[:, None],
            update.float().unsqueeze(-2),
            write[:, None],
        ).to(streams.dtype)
