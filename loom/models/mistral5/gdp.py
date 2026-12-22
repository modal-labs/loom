"""Mistral 5 gated delta products with multiple state updates per token."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom.flops import FlopBatch, FlopCount
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.context import contiguous_context
from loom.layers.gated_delta import delta_scan, gated_norm
from loom.layers.linear import Linear, linear_flops, project_attention_qkv
from loom.parallelism import context_documents

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard

    from .checkpoint import Mistral5Config


class _Decay(nn.Module):
    def __init__(self, heads: int) -> None:
        super().__init__()
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))


class GatedDeltaProduct(nn.Module):
    """Decay once, perform all Householder updates, then read the state."""

    checkpoint_preactivations = False

    def __init__(self, config: Mistral5Config) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        heads, updates = config.gdp_heads, config.gdp_householders
        key, value = heads * config.gdp_key_dim, heads * config.gdp_value_dim
        self.widths = (key, key * updates, value * updates)
        self.wq = Linear(hidden, key, bias=False)
        self.wk = Linear(hidden, key * updates, bias=False)
        self.wv = Linear(hidden, value * updates, bias=False)
        # Mistral stores the depthwise filters as [channels, taps] matrices.
        self.q_conv1d, self.k_conv1d, self.v_conv1d = (
            nn.Linear(config.gdp_conv_size, width, bias=False) for width in self.widths
        )
        self.w_decay = Linear(hidden, heads, bias=False)
        self.w_beta = Linear(hidden, heads * updates, bias=False)
        self.decay = _Decay(heads)
        self.wo_gate = Linear(hidden, value, bias=False)
        self.o_norm = nn.RMSNorm(value, eps=config.rms_norm_eps)
        self.wo = Linear(value, hidden, bias=False)

    def forward(
        self,
        x: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        layout = contiguous_context(context_parallel)
        x = layout.to_contiguous(x)
        packed = context_documents(x, packed, layout.shard)
        qkv = torch.cat(project_attention_qkv(x, (self.wq, self.wk, self.wv)), -1)
        weight = torch.cat(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight)
        )
        c = self.config
        decay, beta = self.w_decay(x), self.w_beta(x)
        if x.device.type == "cpu" and context_parallel is None:
            lengths = packed.physical_lengths if packed else (x.size(1),)
            rows = (t.split(lengths, 1) for t in (qkv, decay, beta))
            out = torch.cat(
                [self._reference(weight, *doc) for doc in zip(*rows, strict=True)], 1
            )
        else:
            out = delta_scan(
                qkv,
                weight,
                self.widths,
                decay,
                beta,
                self.decay.A_log,
                self.decay.dt_bias,
                c.gdp_key_dim,
                c.gdp_value_dim,
                packed,
                layout.shard,
                num_householder=c.gdp_householders,
                lower_bound=c.decay_lower_bound,
                recompute_gdp=self.checkpoint_preactivations,
            )
        if self.checkpoint_preactivations and torch.is_grad_enabled():
            y = checkpoint(
                self._output,
                x,
                out,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=checkpoint_adapter_context,
            )
        else:
            y = self._output(x, out)
        return layout.restore(y)

    def _reference(
        self, weight: Tensor, qkv: Tensor, decay: Tensor, beta: Tensor
    ) -> Tensor:
        """Single-document FP32 recurrence for small CPU models."""
        c = self.config
        heads, updates = c.gdp_heads, c.gdp_householders
        key, value = c.gdp_key_dim, c.gdp_value_dim
        taps = c.gdp_conv_size
        inputs = F.pad(qkv.float(), (0, 0, taps - 1, 0)).unfold(1, taps, 1)
        mixed = F.silu((inputs * weight.float()).sum(-1))
        q, k, v = mixed.split(self.widths, -1)
        q = q.unflatten(-1, (heads, key))
        k = k.unflatten(-1, (heads, updates, key))
        v = v.unflatten(-1, (heads, updates, value))
        q, k = (
            t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k)
        )
        g = -self.decay.A_log.float().exp() * F.softplus(
            decay.float() + self.decay.dt_bias.float()
        )
        if c.decay_lower_bound is not None:
            g = g.clamp_min(c.decay_lower_bound)
        beta = beta.float().sigmoid().unflatten(-1, (heads, updates))
        state = q.new_zeros(len(q), heads, key, value)
        outputs = []
        for t in range(q.size(1)):
            state = state * g[:, t].exp()[..., None, None]
            for i in range(updates):
                direction = k[:, t, :, i, :, None]
                error = v[:, t, :, i] - (state * direction).sum(-2)
                state = (
                    state
                    + direction * error.unsqueeze(-2) * beta[:, t, :, i, None, None]
                )
            outputs.append((state * q[:, t, :, :, None]).sum(-2))
        return (torch.stack(outputs, 1) * key**-0.5).to(qkv.dtype)

    def _output(self, x: Tensor, out: Tensor) -> Tensor:
        # Mamba2 gates before normalizing. Each head has a separate gain.
        return self.wo(
            gated_norm(out, self.wo_gate(x), self.o_norm, "silu", gate_first=True)
        )


def gdp_flops(
    batch: FlopBatch, config: Mistral5Config, input_grad: bool, rank: int
) -> FlopCount:
    hidden, heads = config.hidden_size, config.gdp_heads
    updates = config.gdp_householders
    key, value = heads * config.gdp_key_dim, heads * config.gdp_value_dim
    widths = (key, updates * key, updates * value)
    total = FlopCount()
    for width in (*widths, value):
        total += linear_flops(batch, hidden, width, input_grad=input_grad, rank=rank)
    for width in (heads, heads * updates):
        total += linear_flops(batch, hidden, width, input_grad=input_grad)
    grad = bool(total.backward)
    total += batch.gemm(
        batch.tokens,
        sum(widths),
        config.gdp_conv_size,
        input_grad=grad,
        weight_grad=batch.train_base,
    )
    # State prediction and rank-one update per key, one readout per token.
    work = 2 * batch.tokens * key * config.gdp_value_dim * (2 * updates + 1)
    total += FlopCount(forward=work, backward_activation=2 * work if grad else 0)
    return total + linear_flops(batch, value, hidden, input_grad=grad, rank=rank)
