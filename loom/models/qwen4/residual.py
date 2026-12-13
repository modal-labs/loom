"""Qwen4 hyper-connections mix parallel residual streams before each sublayer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig


def _read(layer: HyperConnection, hidden: Tensor) -> tuple[Tensor, Tensor | None]:
    streams = layer.streams
    x = layer.hc_norm(hidden)
    # Per-channel gates read from all streams. A single scalar per stream
    # controls the later write, shared across that stream's channels.
    low = F.silu(layer.input_mix_weight_down(x) / streams)
    gates = layer.input_mix_weight_up(low).sigmoid()
    mixed = (x * gates).unflatten(-1, (streams, -1)).mean(-2)
    if layer.block_inject_weight is None:
        return mixed, None
    return mixed, (layer.block_inject_weight(x) / streams).sigmoid() * 2


def _inject(hidden: Tensor, update: Tensor, gates: Tensor) -> Tensor:
    if torch.compiler.is_compiling():
        # Only the token count varies. Constant widths let Inductor index
        # the flattened streams without per-element integer division.
        for x in (hidden, update, gates):
            torch._dynamo.mark_static(x, -1)
    return hidden + (gates.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)


# Preserve BF16 boundaries, especially the product rounding before residual addition.
_compiled_read = torch.compile(
    _read, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)
_compiled_inject = torch.compile(
    _inject, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class HyperConnection(nn.Module):
    def __init__(self, config: Qwen4ExpTextConfig, use_combine: bool = True) -> None:
        super().__init__()
        self.streams = config.hc_count
        self.recompute_read = False
        width = self.streams * config.hidden_size
        self.hc_norm = Qwen4ExpTextRMSNorm(
            width, config.hidden_size, config.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = (
            nn.Linear(width, self.streams, bias=False) if use_combine else None
        )

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor | None]:
        read = _compiled_read if hidden.is_cuda else _read
        # Rebuild just the full-width mixing gates, leaving the attention
        # and MoE sublayers outside the replay.
        if self.recompute_read and torch.is_grad_enabled() and hidden.requires_grad:
            return checkpoint(
                read, self, hidden, use_reentrant=False, preserve_rng_state=False
            )
        return read(self, hidden)


def inject(hidden: Tensor, update: Tensor, gates: Tensor | None) -> Tensor:
    """Write the same update back to each residual stream with its own gate."""
    assert gates is not None
    write = _compiled_inject if hidden.is_cuda else _inject
    return write(hidden, update, gates)
