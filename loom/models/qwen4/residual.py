"""Qwen4 hyper-connections mix parallel residual streams before each sublayer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.residual.hyper_connection import (
    gate_grad,
    mix,
    normalize,
    stream_grad,
    supports_streams,
)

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


def _fused_read(
    layer: HyperConnection, hidden: Tensor
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    """The same read with the full-width passes in fused kernels."""
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    x, inv = normalize(hidden, layer.hc_norm.weight, streams, layer.hc_norm.eps)
    pre = F.linear(x, _down_weight(layer)) / streams
    logits = layer.input_mix_weight_up(F.silu(pre[..., :rank]))
    inject = None
    if layer.block_inject_weight is not None:
        inject = pre[..., rank : rank + streams].sigmoid() * 2
    return mix(x, logits, streams), inject, pre, inv


_compiled_read = torch.compile(
    _read, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class _ReadCtx(FunctionCtx[Tensor, Tensor, Tensor]):
    layer: HyperConnection


class _Read(Function):
    @staticmethod
    def forward(
        ctx: _ReadCtx, layer: HyperConnection, hidden: Tensor, *weights: Tensor
    ) -> tuple[Tensor, ...]:
        mixed, gates, pre, inv = _fused_read(layer, hidden)
        ctx.layer = layer
        ctx.save_for_backward(hidden, pre, inv)
        # Returning the residual through this node lets backward add its
        # gradient while writing the RMSNorm gradient.
        return (mixed, hidden) if gates is None else (mixed, hidden, gates)

    @staticmethod
    def backward(
        ctx: _ReadCtx, dm: Tensor, residual: Tensor, di: Tensor | None = None
    ) -> tuple[Tensor | None, ...]:
        """Rebuild the wide mixing logits from the saved low-rank projection."""
        hidden, pre, inv = ctx.saved_tensors
        layer, streams = ctx.layer, ctx.layer.streams
        rank = layer.input_mix_weight_down.out_features
        gain, up = layer.hc_norm.weight, layer.input_mix_weight_up.weight
        down = _down_weight(layer)
        low = pre[..., :rank]
        act = F.silu(low)
        logits = F.linear(act, up)
        train = any(ctx.needs_input_grad[2:])
        dlogits, x = gate_grad(hidden, gain, inv, logits, dm, keep_normalized=train)
        dpre = torch.ops.aten.silu_backward.default(dlogits @ up, low)
        if di is not None:
            gates = pre[..., rank : rank + streams].sigmoid()
            dinject = torch.ops.aten.sigmoid_backward.default(di * 2, gates)
            dpre = torch.cat((dpre, dinject), -1)
        dpre = F.pad(dpre, (0, down.size(0) - dpre.size(-1))) / streams
        projected = dpre @ down
        dh, dgain = stream_grad(
            hidden,
            gain,
            inv,
            logits,
            projected,
            dm,
            residual if ctx.needs_input_grad[1] else None,
            need_gain_grad=ctx.needs_input_grad[2],
        )
        if x is None:
            return None, dh, *(None,) * (len(ctx.needs_input_grad) - 2)
        ddown = dpre.flatten(0, -2).T @ x.flatten(0, -2)
        dup = dlogits.flatten(0, -2).T @ act.flatten(0, -2)
        grads = (dgain, ddown[:rank], dup, ddown[rank : rank + streams])
        return None, dh, *grads[: len(ctx.needs_input_grad) - 2]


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
        if supports_streams(hidden, self.streams) and not torch.is_autocast_enabled(
            "cuda"
        ):
            weights = (
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            if self.block_inject_weight is not None:
                weights = (*weights, self.block_inject_weight.weight)
            if torch.is_grad_enabled() and (
                hidden.requires_grad or any(w.requires_grad for w in weights)
            ):
                mixed, hidden, *gates = _Read.apply(self, hidden.contiguous(), *weights)
                return mixed, hidden, gates[0] if gates else None
            mixed, gates, _, _ = _fused_read(self, hidden.contiguous())
            return mixed, hidden, gates
        read = _compiled_read if hidden.is_cuda else _read
        if self.recompute_read and torch.is_grad_enabled() and hidden.requires_grad:
            mixed, gates, _, _ = checkpoint(
                read, self, hidden, use_reentrant=False, preserve_rng_state=False
            )
        else:
            mixed, gates, _, _ = read(self, hidden)
        return mixed, hidden, gates
