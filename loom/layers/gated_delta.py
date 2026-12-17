"""Packed Gated DeltaNet with context-parallel convolution and recurrent state."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..flops import FlopBatch, FlopCount
from ..hardware import training_gpu_family
from ..kernels.attention.cp_exchange import left_halo
from ..kernels.attention.gated_delta import (
    direct_delta_rule,
    document_offsets,
    gated_delta_rule,
    project_with_delta,
)
from ..kernels.attention.short_conv import QKVConv
from ..parallelism import context_documents
from .adapter_routing import checkpoint_adapter_context, current_adapter_routing
from .context import SegmentedShard, contiguous_context
from .linear import (
    BF16Adapters,
    Linear,
    bf16_adapters,
    linear_flops,
    project_lora_a,
    project_lora_qkv,
)

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from torch.distributed import ProcessGroup

    from ..engine import PackedDocuments
    from ..parallelism import ContextShard


class GatedDeltaConfig(Protocol):
    hidden_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float
    hidden_act: str


@lru_cache(maxsize=64)
def _cpu_offsets(lengths: tuple[int, ...], _inference: bool) -> Tensor:
    # FLA caches chunk indices by tensor identity. Keep the same host copy
    # across layers and avoid pulling document boundaries back from CUDA.
    return torch.tensor(tuple(accumulate(lengths, initial=0)), device="cpu")


@lru_cache(maxsize=8)
def _conv_positions(
    cu: Tensor | None,
    tokens: int,
    prefix: int,
    stream: torch.cuda.Stream,
    _inference: bool,
) -> Tensor:
    # RoPE IDs can be offset or clipped. Only physical document boundaries
    # determine which taps are visible. The first local document may span ranks.
    row = torch.arange(tokens, device=stream.device, dtype=torch.int32)
    if cu is None:
        return row
    doc = torch.bucketize(row, cu[1:], right=True)
    return row - torch.where(doc == 0, -prefix, cu[doc])


@lru_cache(maxsize=8)
def _context(
    lengths: tuple[int, ...],
    widths: tuple[int, ...],
    group: ProcessGroup,
    stream: torch.cuda.Stream,
    _inference: bool,
) -> FLACPContext:
    """Build FLA's contiguous CP context for Loom's possibly uneven shards."""
    from fla.ops.cp import FLACPContext

    ranks = tuple(accumulate(widths, initial=0))
    docs = tuple(accumulate(lengths, initial=0))
    rank = group.rank()
    start, end = ranks[rank : rank + 2]
    first, last = bisect_right(docs, start) - 1, bisect_left(docs, end)
    cpu = torch.tensor(
        (0, *(x - start for x in docs[first + 1 : last]), end - start),
        device="cpu",
        dtype=torch.int32,
    )
    # Count the other shards touched by the first and last local documents.
    before = rank - bisect_right(ranks, docs[first]) + 1
    after = bisect_left(ranks, docs[last]) - rank - 1
    return FLACPContext(
        group=group,
        cu_seqlens=cpu.to(stream.device, non_blocking=True),
        cu_seqlens_cpu=cpu,
        is_first_rank=before == 0,
        is_last_rank=after == 0,
        pre_num_ranks=before,
        post_num_ranks=after,
        pre_num_conv_tokens=start - docs[first],
    )


def delta_inputs(
    qkv: Tensor,
    weight: Tensor,
    widths: tuple[int, int, int],
    packed: PackedDocuments | None,
    cp: ContextShard | None,
) -> tuple[tuple[Tensor, ...], Tensor | None, Tensor | None, FLACPContext | None]:
    """Give the convolution and recurrent scan the same packed document boundaries."""
    # FLA caches chunk indices by offset identity. Training cannot save
    # inference tensors for backward, even when the pack lengths match.
    inference = torch.is_inference_mode_enabled()
    context = None
    if cp is not None and cp.group.size() > 1:
        if torch.is_grad_enabled() and not qkv.requires_grad:
            # Dummy ranks must participate in the reverse exchanges too.
            qkv = qkv.requires_grad_()
        context = _context(
            packed.physical_lengths if packed else (cp.global_length,),
            cp.contiguous_lengths,
            cp.group,
            torch.cuda.current_stream(qkv.device),
            inference,
        )
        cu, cpu = context.cu_seqlens, context.cu_seqlens_cpu
    else:
        cu = packed.cu_seqlens if packed is not None else None
        cpu = (
            _cpu_offsets(packed.physical_lengths, inference)
            if packed is not None
            else None
        )

    inputs = _convolve(qkv, weight, widths, cp, context, cu, cpu)
    return inputs, cu, cpu, context


def _convolve(
    qkv: Tensor,
    weight: Tensor,
    widths: tuple[int, int, int],
    cp: ContextShard | None,
    context: FLACPContext | None,
    cu: Tensor | None,
    cpu: Tensor | None,
) -> tuple[Tensor, ...]:
    if (
        not weight.requires_grad
        and all(w % 128 == 0 for w in widths)
        and weight.size(-1) <= 8
    ):
        positions = _conv_positions(
            cu,
            qkv.size(1),
            (context.pre_num_conv_tokens or 0) if context is not None else 0,
            torch.cuda.current_stream(qkv.device),
            torch.is_inference_mode_enabled(),
        )
        return QKVConv.apply(
            qkv.contiguous(), positions, weight.contiguous(), widths, cp
        )

    from fla.modules.causal_conv1d import causal_conv1d

    initial_state = None
    if context is not None:
        # A short shard's convolution history can span multiple neighbors.
        # Only the first document can inherit taps from the preceding shard.
        taps = weight.size(-1)
        halo = left_halo(qkv, taps - 1, cp)
        if halo is not None:
            assert cu is not None and context.pre_num_conv_tokens is not None
            n = min(context.pre_num_conv_tokens, taps - 1)
            initial_state = torch.nn.functional.pad(
                halo[:, taps - 1 - n :].transpose(1, 2),
                (taps - n, 0, 0, 0, 0, len(cu) - 2),
            )
    convolve = cast(Callable[..., tuple[Tensor, Tensor | None]], causal_conv1d)
    mixed, _ = convolve(
        qkv,
        weight.squeeze(1),
        activation="silu",
        initial_state=initial_state,
        cu_seqlens=cu,
        cu_seqlens_cpu=cpu,
    )
    return mixed.split(widths, -1)


def gated_norm(out: Tensor, z: Tensor, norm: nn.RMSNorm, activation: str) -> Tensor:
    if (
        current_adapter_routing() is not None
        and out.is_cuda
        and out.dtype == z.dtype == torch.bfloat16
        and not norm.weight.requires_grad
    ):
        from ..kernels.attention.gated_norm import FrozenGatedNorm

        # FLA autotunes its reduction over buckets of 65,536 head rows.
        return FrozenGatedNorm.apply(
            out.contiguous(),
            z.contiguous(),
            norm.weight.contiguous(),
            norm.eps,
            activation != "sigmoid",
        ).flatten(-2)

    from fla.modules.norm.fused_norm_gate import rms_norm_gated

    # FLA supports bias-free RMSNorm despite its non-optional bias annotation.
    normalize = cast(Callable[..., Tensor], rms_norm_gated)
    gated = normalize(
        out,
        z.view_as(out),
        weight=norm.weight,
        bias=None,
        activation=activation,
        eps=norm.eps,
    )
    return gated.flatten(-2)


def _project_with_adapters(
    x: Tensor, factors: BF16Adapters, lows: tuple[Tensor, ...]
) -> Tensor:
    if not factors.ends:
        delta = F.linear(lows[0], factors.b[0]).view(*x.shape[:-1], -1)
        return project_with_delta(x, factors.weight, delta)
    return factors.project(x.flatten(0, -2), lows).view(*x.shape[:-1], -1)


class GatedDeltaNet(nn.Module):
    """Depthwise causal convolution and grouped-value delta rule over complete documents."""

    recompute_gate = False

    def __init__(self, config: GatedDeltaConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.output_gate = (
            getattr(config, "output_gate_type", None) or config.hidden_act
        )
        if config.hidden_act not in ("silu", "swish") or self.output_gate not in (
            "silu",
            "swish",
            "sigmoid",
        ):
            raise ValueError(
                "Expected SiLU convolution and SiLU or sigmoid output gate"
            )
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("Value heads must be a multiple of key heads")
        k, v = self.num_k_heads * self.head_k_dim, self.num_v_heads * self.head_v_dim
        self.widths = (k, k, v)
        channels = sum(self.widths)
        self.in_proj_qkv = Linear(hidden, channels, bias=False)
        self.in_proj_z = Linear(hidden, v, bias=False)
        self.in_proj_a = Linear(hidden, self.num_v_heads, bias=False)
        self.in_proj_b = Linear(hidden, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            channels,
            channels,
            config.linear_conv_kernel_dim,
            groups=channels,
            bias=False,
        )
        self.A_log = nn.Parameter(
            torch.empty(self.num_v_heads).uniform_(0.01, 16).log_()
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = nn.RMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = Linear(v, hidden, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        with contiguous_context(
            context_parallel, per_document=current_adapter_routing() is not None
        ) as layout:
            out = self._contiguous(
                layout.to_contiguous(hidden_states), packed, layout.shard
            )
            return layout.restore(out)

    def _contiguous(
        self,
        hidden_states: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        packed = context_documents(hidden_states, packed, cp)
        qkv, a, b, z = self._inputs(hidden_states)
        if isinstance(cp, SegmentedShard):
            out = self._scan_documents(qkv, a, b, cp)
        elif cp is not None and hidden_states.size(0) > 1:
            # FLA CP operates on one packed stream at a time.
            rows = zip(qkv.split(1), a.split(1), b.split(1), strict=True)
            out = torch.cat([self._scan(x, g, beta, None, cp) for x, g, beta in rows])
        else:
            out = self._scan(qkv, a, b, packed, cp)

        if z is not None:
            return self._project_output(out, z)

        # Rebuild the wide Z and gated LoRA input without replaying either
        # collective, the convolution, or the recurrent scan.
        if self.recompute_gate and torch.is_grad_enabled():
            return checkpoint(
                self._gate,
                hidden_states,
                out,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=checkpoint_adapter_context,
            )
        return self._gate(hidden_states, out)

    def _inputs(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.is_autocast_enabled("cuda")
        ):
            routing = current_adapter_routing()
            if routing is not None:
                # Folding the frozen gates into A only for single-slot packs
                # would change the input gradient's reduction order.
                qkv_out, decay, update, gate = project_lora_qkv(
                    x,
                    (self.in_proj_qkv, self.in_proj_a, self.in_proj_b, self.in_proj_z),
                )
                return qkv_out, decay, update, gate
            rows = x.flatten(0, -2)
            qkv = bf16_adapters(self.in_proj_qkv, rows.size(0))
            z = bf16_adapters(self.in_proj_z, rows.size(0))
            a = bf16_adapters(self.in_proj_a, rows.size(0))
            b = bf16_adapters(self.in_proj_b, rows.size(0))
            if qkv is not None and z is not None and a is not None and b is not None:
                # A contiguous CP shard often sees just one of the adapters.
                factors = qkv.a[0], a.a[0], b.a[0], z.a[0], a.weight, b.weight
                uq, ua, ub, uz, decay, update = project_lora_a(
                    x, torch.cat(factors)
                ).split([w.size(0) for w in factors], -1)
                return (
                    project_with_delta(x, qkv.weight, F.linear(uq, qkv.b[0])),
                    decay + F.linear(ua, a.b[0]),
                    update + F.linear(ub, b.b[0]),
                    project_with_delta(x, z.weight, F.linear(uz, z.b[0])),
                )
        return self.in_proj_qkv(x), self.in_proj_a(x), self.in_proj_b(x), None

    def _scan_documents(
        self, qkv: Tensor, a: Tensor, b: Tensor, cp: SegmentedShard
    ) -> Tensor:
        # Every rank owns the same number of rows in each document.
        widths = tuple(part.position_ids.size(1) for part in cp.parts)
        weight = self.conv1d.weight
        if (
            cp.group.size() == 2
            and self.head_k_dim == self.head_v_dim == 128
            and not weight.requires_grad
            and 1 < weight.size(-1) <= 8
            and qkv.dtype == torch.bfloat16
            and training_gpu_family(qkv.device) == "blackwell"
        ):
            cu = document_offsets(
                widths,
                torch.cuda.current_stream(qkv.device),
                torch.is_inference_mode_enabled(),
            )
            if torch.is_grad_enabled() and not qkv.requires_grad:
                qkv = qkv.requires_grad_()
            q, k, v = QKVConv.apply(
                qkv.contiguous(), cu, weight.contiguous(), self.widths, cp, widths
            )
            return direct_delta_rule(
                q.unflatten(-1, (-1, self.head_k_dim)),
                k.unflatten(-1, (-1, self.head_k_dim)),
                v.unflatten(-1, (-1, self.head_v_dim)),
                a,
                b,
                self.A_log,
                self.dt_bias,
                cp.group,
                widths,
            )

        segments = zip(
            qkv.split(widths, 1),
            a.split(widths, 1),
            b.split(widths, 1),
            cp.parts,
            strict=True,
        )
        return torch.cat(
            [
                self._scan(x, g, beta, part.packed, part)
                for x, g, beta, part in segments
            ],
            dim=1,
        )

    def _scan(
        self,
        qkv: Tensor,
        a: Tensor,
        b: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        (q, k, v), cu, cpu, context = delta_inputs(
            qkv, self.conv1d.weight, self.widths, packed, cp
        )
        q = q.unflatten(-1, (-1, self.head_k_dim))
        k = k.unflatten(-1, (-1, self.head_k_dim))
        v = v.unflatten(-1, (-1, self.head_v_dim))
        invariant = current_adapter_routing() is not None
        if (
            invariant
            and context is not None
            and cp is not None
            and (packed is None or len(packed.physical_lengths) == 1)
            and cp.contiguous_lengths == (q.size(1),) * cp.group.size()
            and self.head_k_dim == self.head_v_dim == 128
            and q.dtype == torch.bfloat16
            and training_gpu_family(q.device) == "blackwell"
        ):
            return direct_delta_rule(q, k, v, a, b, self.A_log, self.dt_bias, cp.group)
        return gated_delta_rule(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            cu,
            cpu,
            context,
            batch_invariant=invariant,
        )

    def _project_output(self, out: Tensor, z: Tensor) -> Tensor:
        # Keep the gate preactivation. Only the adapter A gradient needs the
        # normalized, gated tensor, so stop replay before the wide projection.
        if self.recompute_gate and torch.is_grad_enabled():
            adapter = bf16_adapters(self.out_proj, z.size(0) * z.size(1))
            if adapter is not None:

                def prepare(out: Tensor, z: Tensor) -> tuple[Tensor, ...]:
                    gated = self._normalize(out, z)
                    return gated, *adapter.project_a(gated.flatten(0, -2))

                gated, *lows = checkpoint(
                    prepare,
                    out,
                    z,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    context_fn=checkpoint_adapter_context,
                )
                return _project_with_adapters(gated, adapter, tuple(lows))
        return self.out_proj(self._normalize(out, z))

    def _gate(self, hidden_states: Tensor, out: Tensor) -> Tensor:
        return self.out_proj(self._normalize(out, self.in_proj_z(hidden_states)))

    def _normalize(self, out: Tensor, z: Tensor) -> Tensor:
        return gated_norm(out, z, self.norm, self.output_gate)


def gated_delta_flops(
    batch: FlopBatch,
    config: GatedDeltaConfig,
    input_grad: bool,
    rank: int,
    *,
    adapt_gates: bool = True,
) -> FlopCount:
    width, heads = config.hidden_size, config.linear_num_value_heads
    value = heads * config.linear_value_head_dim
    qkv = 2 * config.linear_num_key_heads * config.linear_key_head_dim + value
    total = FlopCount()
    for outputs in (qkv, value):
        total += linear_flops(batch, width, outputs, input_grad=input_grad, rank=rank)
    gate = linear_flops(
        batch, width, heads, input_grad=input_grad, rank=rank if adapt_gates else 0
    )
    total += gate + gate
    grad = bool(total.backward)
    # Depthwise causal convolution, then three products per token and head:
    # state prediction, rank-one state update and state readout.
    total += batch.gemm(
        batch.tokens,
        qkv,
        config.linear_conv_kernel_dim,
        input_grad=grad,
        weight_grad=batch.train_base,
    )
    work = 6 * batch.tokens * config.linear_key_head_dim * value
    total += FlopCount(forward=work, backward_activation=2 * work if grad else 0)
    return total + linear_flops(batch, value, width, rank=rank, input_grad=grad)
