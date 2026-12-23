"""MoE graph scratch shared by local and peer expert kernels."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor

from ..lora import lora_linear, weight_gradient


class MoECapture:
    """Scratch shared by all layers. Only one backward uses it at a time."""

    def __init__(
        self,
        device: torch.device,
        tokens: int,
        hidden: int,
        topk: int,
        rank: int,
        down_rank: int,
        gated: bool,
        recompute: bool,
    ) -> None:
        self.recompute = recompute
        self.tape_owner: torch.cuda.CUDAGraph | None = None
        self.live_tokens = torch.empty((), device=device, dtype=torch.long)
        self.max_tokens = torch.empty_like(self.live_tokens)
        self.max_rows = torch.empty_like(self.live_tokens)
        self.dy = torch.empty(tokens, hidden, device=device, dtype=torch.bfloat16)
        self.topk = topk
        if rank:
            rows = tokens * topk
            self.projections = 2 if gated else 1
            self.dlow = self.dy.new_empty(tokens, self.projections * rank)
            self.reduced = self.dlow.new_empty(rows, down_rank)
            self.dresidual = self.dlow.new_empty(rows, hidden)

    def save_gate(self, grad: Tensor) -> None:
        self.dlow[: grad.size(0)].copy_(grad)

    def save_down(self, reduced: Tensor, grad: Tensor) -> None:
        self.reduced[: grad.size(0)].copy_(reduced)
        self.dresidual[: grad.size(0)].copy_(grad)

    def lora_gradients(self, x: Tensor, rank: int, maximum: int) -> tuple[Tensor, ...]:
        # Padding the reduction dimension can change cuBLAS's split-K order.
        n = x.size(0)
        source = weight_gradient(self.dlow[:n], x).float().chunk(self.projections)
        rows = maximum * self.topk
        down = weight_gradient(self.dresidual[:rows], self.reduced[:rows])
        return *source, down[:, :rank].float()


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


def project_down_lora(reduced: Tensor, down_b: Tensor) -> Tensor:
    residual = lora_linear(reduced, down_b)
    # The backward of the shared B projection needs the unpadded row count.
    if (capture := current_capture()) is not None:
        residual.register_hook(lambda grad: capture.save_down(reduced, grad))
    return residual
