"""Qwen4 hyper-connections mix parallel residual streams before each sublayer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.residual.hyper_connection import (
    activate,
    activate_grad,
    can_fuse_inject,
    checked_stream_width,
    gate_grad,
    inject,
    inject_grad,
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


def _eager(
    layer: HyperConnection, hidden: Tensor
) -> tuple[Tensor, Tensor, Tensor | None]:
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    rows = hidden.float().unflatten(-1, (streams, -1))
    inv = torch.rsqrt(rows.square().mean(-1, keepdim=True) + layer.hc_norm.eps)
    # Keep separate casts so both gradients accumulate at the input dtype.
    scaled = hidden.float().unflatten(-1, (streams, -1)) * inv
    x = (scaled.flatten(-2) * (1 + layer.hc_norm.weight.float())).to(hidden.dtype)
    pre = F.linear(x, _down_weight(layer)) / streams
    logits = layer.input_mix_weight_up(F.silu(pre[..., :rank]))
    mixed = (x * logits.sigmoid()).unflatten(-1, (streams, -1)).mean(-2)
    gates = None
    if layer.block_inject_weight is not None:
        gates = pre[..., rank : rank + streams].sigmoid() * 2
    return mixed, hidden, gates


def _read(
    layer: HyperConnection,
    hidden: Tensor,
    update: Tensor | None,
    write: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor]:
    streams = layer.streams
    rank = layer.input_mix_weight_down.out_features
    hidden, x, inv = normalize(
        hidden, layer.hc_norm.weight, streams, layer.hc_norm.eps, update, write
    )
    pre = F.linear(x, _down_weight(layer))
    # Channels have individual read gates. A scalar per stream controls the write.
    act, gates = activate(
        pre, rank, streams, inject=layer.block_inject_weight is not None
    )
    logits = layer.input_mix_weight_up(act)
    return mix(x, logits, streams), hidden, gates, pre, inv


class _ReadCtx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]):
    layer: HyperConnection


class _Read(Function):
    @staticmethod
    def forward(
        ctx: _ReadCtx,
        layer: HyperConnection,
        hidden: Tensor,
        update: Tensor | None,
        write: Tensor | None,
        *weights: Tensor,
    ) -> tuple[Tensor, ...]:
        mixed, residual, gates, pre, inv = _read(layer, hidden, update, write)
        ctx.layer = layer
        # The attention read already saves hidden. Replay the gated update
        # in backward instead of retaining another full set of streams.
        ctx.save_for_backward(hidden, pre, inv, update, write)
        # Returning the residual through this node lets backward add its
        # gradient while writing the RMSNorm gradient.
        return (mixed, residual) if gates is None else (mixed, residual, gates)

    @staticmethod
    def backward(
        ctx: _ReadCtx, dm: Tensor, residual: Tensor, di: Tensor | None = None
    ) -> tuple[Tensor | None, ...]:
        """Rebuild the wide mixing logits from the saved low-rank projection."""
        hidden, pre, inv, update, write = ctx.saved_tensors
        layer, streams = ctx.layer, ctx.layer.streams
        rank = layer.input_mix_weight_down.out_features
        gain, up = layer.hc_norm.weight, layer.input_mix_weight_up.weight
        down = _down_weight(layer)
        act, _ = activate(pre, rank, streams, inject=False)
        logits = F.linear(act, up)
        train = any(ctx.needs_input_grad[4:])
        dlogits, x = gate_grad(
            hidden, update, write, gain, inv, logits, dm, keep_normalized=train
        )
        dpre = activate_grad(pre, dlogits @ up, di, streams)
        projected = dpre @ down
        dh, dgain = stream_grad(
            hidden,
            update,
            write,
            gain,
            inv,
            logits,
            projected,
            dm,
            residual if any(ctx.needs_input_grad[1:4]) else None,
            need_gain_grad=ctx.needs_input_grad[4],
        )
        du = dw = None
        if dh is not None and update is not None:
            assert write is not None
            du, dw = inject_grad(dh, update, write)
        if x is None:
            return None, dh, du, dw, *(None,) * (len(ctx.needs_input_grad) - 4)
        ddown = dpre.flatten(0, -2).T @ x.flatten(0, -2)
        dup = dlogits.flatten(0, -2).T @ act.flatten(0, -2)
        grads = (dgain, ddown[:rank], dup, ddown[rank : rank + streams])
        return None, dh, du, dw, *grads[: len(ctx.needs_input_grad) - 4]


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
        if (update is None) != (write is None):
            raise ValueError("Expected both an update and its write gates")
        if update is not None and write is not None:
            if write.size(-1) != self.streams:
                raise ValueError(f"Expected {self.streams} write gates")
            if not fused or not can_fuse_inject(hidden, update, write):
                return _eager(self, inject(hidden, update, write))
            update, write = update.contiguous(), write.contiguous()
        if not fused:
            return _eager(self, hidden)

        hidden = hidden.contiguous()
        if torch.is_grad_enabled():
            weights = (
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            if self.block_inject_weight is not None:
                weights = (*weights, self.block_inject_weight.weight)
            if any(
                w is not None and w.requires_grad
                for w in (hidden, update, write, *weights)
            ):
                mixed, hidden, *gates = _Read.apply(
                    self, hidden, update, write, *weights
                )
                return mixed, hidden, gates[0] if gates else None
        mixed, hidden, gates, _, _ = _read(self, hidden, update, write)
        return mixed, hidden, gates
