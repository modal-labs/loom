"""Qwen4 hyper-connections mix parallel residual streams before each sublayer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.hyper_connection import inject as inject
from loom.kernels.hyper_connection import stream_grad, supports_streams

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig


def _down_weight(layer: HyperConnection) -> Tensor:
    down = layer.input_mix_weight_down.weight
    if layer.block_inject_weight is None:
        return down
    # Read the wide activation once. Pad only the small projection to keep
    # the BF16 GEMM aligned to 16 bytes.
    pad = -(down.size(0) + layer.streams) % 8
    extra = F.pad(layer.block_inject_weight.weight, (0, 0, 0, pad))
    return torch.cat((down, extra))


def _normalize(layer: HyperConnection, hidden: Tensor, inv: Tensor) -> Tensor:
    rows = hidden.float().unflatten(-1, (layer.streams, -1))
    gain = 1 + layer.hc_norm.weight.float()
    return ((rows * inv).flatten(-2) * gain).to(hidden.dtype)


def _read(
    layer: HyperConnection, hidden: Tensor
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    rows = hidden.float().unflatten(-1, (streams, -1))
    inv = torch.rsqrt(rows.square().mean(-1, keepdim=True) + layer.hc_norm.eps)
    x = _normalize(layer, hidden, inv)
    pre = F.linear(x, _down_weight(layer)) / streams
    # Per-channel gates read from all streams. A single scalar per stream
    # controls the later write, shared across that stream's channels.
    gates = layer.input_mix_weight_up(F.silu(pre[..., :rank])).sigmoid()
    mixed = (x * gates).unflatten(-1, (streams, -1)).mean(-2)
    inject = None
    if layer.block_inject_weight is not None:
        inject = pre[..., rank : rank + streams].sigmoid() * 2
    return mixed, inject, pre, inv


def _replay(
    layer: HyperConnection,
    hidden: Tensor,
    pre: Tensor,
    inv: Tensor,
    dm: Tensor,
    di: Tensor,
) -> tuple[Tensor, Tensor]:
    """Rebuild just the wide mixing logits and differentiate both projections."""
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    low = pre[..., :rank]
    logits = layer.input_mix_weight_up(F.silu(low))
    x = _normalize(layer, hidden, inv).unflatten(-1, (streams, -1))
    dg = (dm / streams).unsqueeze(-2) * x
    dlogits = torch.ops.aten.sigmoid_backward.default(dg.flatten(-2), logits.sigmoid())
    dlow = torch.ops.aten.silu_backward.default(
        dlogits @ layer.input_mix_weight_up.weight, low
    )
    gates = pre[..., rank : rank + streams].sigmoid()
    dinject = torch.ops.aten.sigmoid_backward.default(di * 2, gates)
    dpre = F.pad(torch.cat((dlow, dinject), -1), (0, pre.size(-1) - rank - streams))
    return logits, (dpre / streams) @ _down_weight(layer)


_compiled_read = torch.compile(
    _read, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)
_compiled_replay = torch.compile(
    _replay, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class _ReadCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    layer: HyperConnection


class _FrozenRead(Function):
    @staticmethod
    def forward(
        ctx: _ReadCtx, layer: HyperConnection, hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixed, gates, pre, inv = _compiled_read(layer, hidden)
        assert gates is not None
        ctx.layer = layer
        ctx.save_for_backward(hidden, pre, inv)
        # Returning the residual through this node lets backward add its
        # gradient while writing the RMSNorm gradient.
        return mixed, hidden, gates

    @staticmethod
    def backward(
        ctx: _ReadCtx, dm: Tensor, residual: Tensor, di: Tensor
    ) -> tuple[None, Tensor]:
        hidden, pre, inv = ctx.saved_tensors
        logits, projected = _compiled_replay(ctx.layer, hidden, pre, inv, dm, di)
        return None, stream_grad(
            hidden, ctx.layer.hc_norm.weight, inv, logits, projected, dm, residual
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

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        read = _compiled_read if hidden.is_cuda else _read
        if self.recompute_read and torch.is_grad_enabled() and hidden.requires_grad:
            if (
                self.block_inject_weight is not None
                and supports_streams(hidden, self.streams)
                and not torch.is_autocast_enabled("cuda")
                and not any(p.requires_grad for p in self.parameters())
            ):
                return _FrozenRead.apply(self, hidden.contiguous())
            mixed, gates, _, _ = checkpoint(
                read, self, hidden, use_reentrant=False, preserve_rng_state=False
            )
        else:
            mixed, gates, _, _ = read(self, hidden)
        return mixed, hidden, gates
