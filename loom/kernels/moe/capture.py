"""MoE graph scratch shared by local and peer expert kernels."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor


class MoECapture:
    """Scratch shared by all layers. Only one backward uses it at a time."""

    def __init__(
        self,
        device: torch.device,
        tokens: int,
        hidden: int,
        topk: int,
        recompute: bool,
    ) -> None:
        self.recompute = recompute
        self.tape_owner: torch.cuda.CUDAGraph | None = None
        self.live_rows = torch.empty((), device=device, dtype=torch.long)
        self.max_rows = torch.empty_like(self.live_rows)
        self.dy = torch.empty(tokens, hidden, device=device, dtype=torch.bfloat16)
        self.topk = topk


_capture: ContextVar[MoECapture | None] = ContextVar("moe_capture", default=None)


@contextmanager
def use_capture(capture: MoECapture) -> Generator[None]:
    token = _capture.set(capture)
    try:
        yield
    finally:
        _capture.reset(token)


def current_capture() -> MoECapture | None:
    return _capture.get()


def live_moe_rows() -> Tensor | None:
    capture = current_capture()
    return capture.max_rows if capture is not None else None
