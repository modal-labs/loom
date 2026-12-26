"""Qwen4 hyper-connections mix parallel residual streams before each sublayer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.residual.hyper_connection import (
    checked_stream_width,
    gate_grad,
    inject,
    mix,
    normalize,
    stream_grad,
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


def _read(
    layer: HyperConnection, hidden: Tensor, *, fused: bool
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    if fused:
        x, inv = normalize(hidden, layer.hc_norm.weight, streams, layer.hc_norm.eps)
    else:
        rows = hidden.float().unflatten(-1, (streams, -1))
        inv = torch.rsqrt(rows.square().mean(-1, keepdim=True) + layer.hc_norm.eps)
        # Keep separate casts so both gradients accumulate at the input dtype.
        scaled = hidden.float().unflatten(-1, (streams, -1)) * inv
        x = (scaled.flatten(-2) * (1 + layer.hc_norm.weight.float())).to(hidden.dtype)
    pre = F.linear(x, _down_weight(layer)) / streams
    logits = layer.input_mix_weight_up(F.silu(pre[..., :rank]))
    # Channels have individual read gates. A scalar per stream controls the write.
    mixed = (
        mix(x, logits, streams)
        if fused
        else (x * logits.sigmoid()).unflatten(-1, (streams, -1)).mean(-2)
    )
    gates = None
    if layer.block_inject_weight is not None:
        gates = pre[..., rank : rank + streams].sigmoid() * 2
    return mixed, gates, pre, inv


class _ReadCtx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]):
    layer: HyperConnection


class _Read(Function):
    @staticmethod
    def forward(
        ctx: _ReadCtx,
        layer: HyperConnection,
        hidden: Tensor,
        replay: tuple[Tensor, Tensor, Tensor] | None,
        *weights: Tensor,
    ) -> tuple[Tensor, ...]:
        mixed, gates, pre, inv = _read(layer, hidden, fused=True)
        ctx.layer = layer
        # The attention read and inject already hold the inputs to the write.
        # Replay it in backward to avoid saving a second full set of streams.
        ctx.save_for_backward(pre, inv, *(replay or (hidden, None, None)))
        # Returning the residual through this node lets backward add its
        # gradient while writing the RMSNorm gradient.
        return (mixed, hidden) if gates is None else (mixed, hidden, gates)

    @staticmethod
    def backward(
        ctx: _ReadCtx, dm: Tensor, residual: Tensor, di: Tensor | None = None
    ) -> tuple[Tensor | None, ...]:
        """Rebuild the wide mixing logits from the saved low-rank projection."""
        pre, inv, hidden, update, write = ctx.saved_tensors
        if update is not None:
            hidden = inject(hidden, update, write)
        layer, streams = ctx.layer, ctx.layer.streams
        rank = layer.input_mix_weight_down.out_features
        gain, up = layer.hc_norm.weight, layer.input_mix_weight_up.weight
        down = _down_weight(layer)
        low = pre[..., :rank]
        act = F.silu(low)
        logits = F.linear(act, up)
        train = any(ctx.needs_input_grad[3:])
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
            need_gain_grad=ctx.needs_input_grad[3],
        )
        if x is None:
            return None, dh, *(None,) * (len(ctx.needs_input_grad) - 2)
        ddown = dpre.flatten(0, -2).T @ x.flatten(0, -2)
        dup = dlogits.flatten(0, -2).T @ act.flatten(0, -2)
        grads = (dgain, ddown[:rank], dup, ddown[rank : rank + streams])
        return None, dh, None, *grads[: len(ctx.needs_input_grad) - 3]


class HyperConnection(nn.Module):
    def __init__(self, config: Qwen4ExpTextConfig, use_combine: bool = True) -> None:
        super().__init__()
        self.streams = config.hc_count
        width = checked_stream_width(self.streams, config.hidden_size)
        self.hc_norm = Qwen4ExpTextRMSNorm(
            width, config.hidden_size, config.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = (
            nn.Linear(width, self.streams, bias=False) if use_combine else None
        )

    def forward(
        self, hidden: Tensor, update: Tensor | None = None, write: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        replay = None
        if (update is None) != (write is None):
            raise ValueError("Expected both an update and its write gates")
        if update is not None and write is not None:
            replay = (hidden, update, write)
            hidden = inject(*replay)
        width = self.input_mix_weight_down.in_features
        if hidden.numel() == 0 or hidden.size(-1) != width:
            raise ValueError(
                f"Expected nonempty residuals of width {width}, got {hidden.shape}"
            )
        fused = (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_autocast_enabled("cuda")
        )
        if fused and torch.is_grad_enabled():
            weights = (
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            if self.block_inject_weight is not None:
                weights = (*weights, self.block_inject_weight.weight)
            if hidden.requires_grad or any(w.requires_grad for w in weights):
                mixed, hidden, *gates = _Read.apply(
                    self, hidden.contiguous(), replay, *weights
                )
                return mixed, hidden, gates[0] if gates else None
        mixed, gates, _, _ = _read(
            self, hidden.contiguous() if fused else hidden, fused=fused
        )
        return mixed, hidden, gates
