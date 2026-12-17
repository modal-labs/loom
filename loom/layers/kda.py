"""Kimi Delta Attention with per-channel decay and packed context parallelism."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..flops import FlopBatch, FlopCount
from ..kernels.attention.gated_delta import document_offsets
from ..kernels.attention.kda import KDAState, kimi_delta_rule
from ..kernels.attention.short_conv import QKVConv
from ..parallelism import context_documents
from .adapter_routing import checkpoint_adapter_context, current_adapter_routing
from .context import SegmentedShard, contiguous_context
from .gated_delta import _context, delta_inputs, gated_norm
from .linear import Linear, linear_flops, project_attention_qkv

if TYPE_CHECKING:
    from ..engine import PackedDocuments
    from ..parallelism import ContextShard


class KDAConfig(Protocol):
    @property
    def hidden_size(self) -> int: ...
    @property
    def rms_norm_eps(self) -> float: ...
    @property
    def linear_attn_config(self) -> Mapping[str, Any]: ...


class KDA(nn.Module):
    """Bounded forget gate and a full or factorized sigmoid output gate."""

    recompute_gate = False

    def __init__(self, config: KDAConfig, *, decay_size: int | None = None) -> None:
        super().__init__()
        c = config.linear_attn_config
        self.heads = c["num_heads"]
        self.dim = c["head_dim"]
        self.lower_bound = c["gate_lower_bound"]
        self.width = width = self.heads * self.dim
        hidden = config.hidden_size
        taps = c["short_conv_kernel_size"]
        self.q_proj = Linear(hidden, width, bias=False)
        self.k_proj = Linear(hidden, width, bias=False)
        self.v_proj = Linear(hidden, width, bias=False)
        self.q_conv1d = nn.Conv1d(width, width, taps, groups=width, bias=False)
        self.k_conv1d = nn.Conv1d(width, width, taps, groups=width, bias=False)
        self.v_conv1d = nn.Conv1d(width, width, taps, groups=width, bias=False)
        self.b_proj = Linear(hidden, self.heads, bias=False)
        self.f_a_proj = Linear(hidden, self.dim, bias=False)
        self.f_b_proj = Linear(self.dim, width, bias=False)
        # Some checkpoints pad the per-head decay vector. Keep its storage
        # shape intact and pass only the active entries to the scan.
        if decay_size is not None and decay_size < self.heads:
            raise ValueError("KDA needs at least one decay parameter per head")
        self.A_log = nn.Parameter(
            torch.zeros(decay_size or self.heads, dtype=torch.float32)
        )
        self.dt_bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        if c.get("use_full_rank_gate", False):
            self.g_proj = Linear(hidden, width, bias=False)
        else:
            self.g_a_proj = Linear(hidden, self.dim, bias=False)
            self.g_b_proj = Linear(self.dim, width, bias=False)
        self.o_norm = nn.RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.o_proj = Linear(width, hidden, bias=False)

    def forward(
        self,
        x: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        states: list[KDAState] | None = None,
    ) -> Tensor:
        with contiguous_context(
            context_parallel, per_document=current_adapter_routing() is not None
        ) as layout:
            out = self._contiguous(
                layout.to_contiguous(x), packed, layout.shard, states
            )
            return layout.restore(out)

    def _contiguous(
        self,
        x: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        states: list[KDAState] | None,
    ) -> Tensor:
        packed = context_documents(x, packed, cp)
        qkv = torch.cat(
            project_attention_qkv(x, (self.q_proj, self.k_proj, self.v_proj)), -1
        )
        weight = torch.cat(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight)
        )
        decay = self.f_b_proj(self.f_a_proj(x))
        beta = self.b_proj(x).float()
        if states is not None and not states:
            states.extend(KDAState() for _ in range(x.size(0)))
        if cp is not None and x.size(0) > 1:
            # FLA CP processes a single packed stream per call.
            rows = zip(qkv.split(1), decay.split(1), beta.split(1), strict=True)
            out = torch.cat(
                [
                    self._scan(q, weight, g, b, None, cp, states[i] if states else None)
                    for i, (q, g, b) in enumerate(rows)
                ]
            )
        else:
            out = self._scan(
                qkv, weight, decay, beta, packed, cp, states[0] if states else None
            )
        if self.recompute_gate and torch.is_grad_enabled():
            return checkpoint(
                self._output,
                x,
                out,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=checkpoint_adapter_context,
            )
        return self._output(x, out)

    def _scan(
        self,
        qkv: Tensor,
        weight: Tensor,
        decay: Tensor,
        beta: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        state: KDAState | None,
    ) -> Tensor:
        channels = (self.width, self.width, self.width)
        widths = None
        if isinstance(cp, SegmentedShard):
            widths = tuple(part.position_ids.size(1) for part in cp.parts)
            stream = torch.cuda.current_stream(qkv.device)
            inference = torch.is_inference_mode_enabled()
            context = _context(
                (cp.global_length,), cp.widths, cp.group, stream, inference
            )
            cu, cpu = document_offsets(widths, stream, inference), None
            if cp.group.size() == 2 and not weight.requires_grad:
                if torch.is_grad_enabled() and not qkv.requires_grad:
                    qkv = qkv.requires_grad_()
                q, k, v = QKVConv.apply(
                    qkv.contiguous(), cu, weight.contiguous(), channels, cp, widths
                )
            else:
                rows = zip(qkv.split(widths, 1), cp.parts, strict=True)
                parts = [
                    delta_inputs(x, weight, channels, part.packed, part)[0]
                    for x, part in rows
                ]
                q, k, v = (torch.cat(xs, 1) for xs in zip(*parts, strict=True))
        else:
            (q, k, v), cu, cpu, context = delta_inputs(
                qkv, weight, channels, packed, cp
            )
            if cp is None and packed is not None:
                widths = packed.physical_lengths
        shape = (self.heads, self.dim)
        return kimi_delta_rule(
            q.unflatten(-1, shape),
            k.unflatten(-1, shape),
            v.unflatten(-1, shape),
            decay.unflatten(-1, shape),
            beta,
            self.A_log[: self.heads],
            self.dt_bias,
            self.lower_bound,
            cu,
            cpu,
            context,
            state,
            batch_invariant=current_adapter_routing() is not None
            and (cp is None or cp.contiguous_lengths == (q.size(1),) * cp.group.size()),
            widths=widths,
        )

    def _output(self, x: Tensor, out: Tensor) -> Tensor:
        if hasattr(self, "g_proj"):
            gate = self.g_proj(x)
        else:
            gate = self.g_b_proj(self.g_a_proj(x))
        return self.o_proj(gated_norm(out, gate, self.o_norm, "sigmoid"))


def kda_flops(
    batch: FlopBatch, config: KDAConfig, input_grad: bool, rank: int
) -> FlopCount:
    c = config.linear_attn_config
    hidden, heads, dim = config.hidden_size, c["num_heads"], c["head_dim"]
    width = heads * dim
    total = linear_flops(batch, hidden, heads, input_grad=input_grad)
    for _ in range(3):
        total += linear_flops(batch, hidden, width, input_grad=input_grad, rank=rank)
    # LoRA targets Q/K/V and the output projection. Full training also updates the gates.
    factorized = linear_flops(batch, hidden, dim, input_grad=input_grad)
    factorized += linear_flops(
        batch, dim, width, input_grad=input_grad or batch.train_base
    )
    total += factorized
    total += (
        linear_flops(batch, hidden, width, input_grad=input_grad)
        if c.get("use_full_rank_gate", False)
        else factorized
    )
    grad = bool(total.backward)
    total += batch.gemm(
        batch.tokens,
        3 * width,
        c["short_conv_kernel_size"],
        input_grad=grad,
        weight_grad=batch.train_base,
    )
    # Prediction, state update and readout. As for GDN, exclude elementwise decay.
    work = 6 * batch.tokens * width * dim
    total += FlopCount(forward=work, backward_activation=2 * work if grad else 0)
    return total + linear_flops(batch, width, hidden, input_grad=grad, rank=rank)
