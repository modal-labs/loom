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
from ..kernels.attention.cp.exchange import HaloExchange
from ..kernels.attention.recurrent.scan import delta_rule, document_offsets
from ..kernels.attention.short_conv import QKVConv
from ..parallelism import context_documents
from .adapter_routing import checkpoint_adapter_context, current_adapter_routing
from .context import SegmentedShard, contiguous_context
from .linear import (
    Linear,
    bf16_adapters,
    linear_flops,
    project_lora_qkv,
)

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from torch.distributed import ProcessGroup

    from ..engine import PackedDocuments
    from ..kernels.attention.recurrent.kda import KDAState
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


@lru_cache(maxsize=8)
def _conv_positions(
    cu: Tensor,
    tokens: int,
    prefix: int,
    stream: torch.cuda.Stream,
    _inference: bool,
) -> Tensor:
    # RoPE IDs can be offset or clipped. Only physical document boundaries
    # determine which taps are visible. The first local document may span ranks.
    row = torch.arange(tokens, device=stream.device, dtype=torch.int32)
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


def delta_scan(
    qkv: Tensor,
    weight: Tensor,
    channels: tuple[int, int, int],
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    key_dim: int,
    value_dim: int,
    packed: PackedDocuments | None,
    cp: ContextShard | None,
    *,
    lower_bound: float | None = None,
    state: KDAState | None = None,
    num_householder: int | None = None,
    recompute_gdp: bool = False,
) -> Tensor:
    """Convolve and scan the same packed row, including rectangular batches."""
    batch, tokens = qkv.shape[:2]
    qkv, a, b = (x.flatten(0, 1).unsqueeze(0) for x in (qkv, a, b))
    inference = torch.is_inference_mode_enabled()
    context = None
    group = cp.group if cp is not None and cp.group.size() > 1 else None
    lengths = packed.physical_lengths if packed else (tokens,) * batch
    if group is not None and cp is not None:
        if torch.is_grad_enabled() and not qkv.requires_grad:
            # Dummy ranks must participate in reverse exchanges too.
            qkv = qkv.requires_grad_()
        if isinstance(cp, SegmentedShard):
            lengths = cp.document_widths
        elif (packed and len(lengths) > 1) or cp.widths != (tokens,) * group.size():
            # Explicit contiguous shards can start and end in different
            # documents, unlike the trainer's document-aware redistribution.
            context = _context(
                lengths if packed else (cp.global_length,),
                cp.widths,
                group,
                torch.cuda.current_stream(qkv.device),
                inference,
            )
            group = None
        else:
            lengths = (tokens,) * batch

    if context is not None:
        cu, cpu = context.cu_seqlens, context.cu_seqlens_cpu
        assert cu is not None and cpu is not None
    else:
        cu, cpu = document_offsets(lengths, qkv.device)
    (q, k, v), kv_update_major = _convolve(
        qkv,
        weight,
        channels,
        HaloExchange(
            cp, weight.size(-1) - 1, widths=lengths if group is not None else ()
        ),
        context,
        cu,
        cpu,
        silu=num_householder is None,
        gdp_heads=channels[0] // key_dim if num_householder else 0,
    )
    q, k, v = (
        q.unflatten(-1, (-1, key_dim)),
        k.unflatten(-1, (-1, key_dim)),
        v.unflatten(-1, (-1, value_dim)),
    )
    if lower_bound is not None and num_householder is None:
        a = a.view_as(q)
    out = delta_rule(
        q,
        k,
        v,
        a,
        b,
        log_decay,
        dt_bias,
        group,
        lengths,
        lower_bound=lower_bound,
        state=state,
        context=context,
        num_householder=num_householder,
        recompute_gdp=recompute_gdp,
        kv_update_major=kv_update_major,
    )
    return out.view(batch, tokens, *out.shape[2:])


def _convolve(
    qkv: Tensor,
    weight: Tensor,
    widths: tuple[int, int, int],
    exchange: HaloExchange,
    context: FLACPContext | None,
    cu: Tensor,
    cpu: Tensor,
    *,
    silu: bool,
    gdp_heads: int,
) -> tuple[tuple[Tensor, ...], bool]:
    if (
        not weight.requires_grad
        and all(w % 128 == 0 for w in widths)
        and weight.size(-1) <= 8
    ):
        positions = (
            cu
            if exchange.widths
            else _conv_positions(
                cu,
                qkv.size(1),
                (context.pre_num_conv_tokens or 0) if context is not None else 0,
                torch.cuda.current_stream(qkv.device),
                torch.is_inference_mode_enabled(),
            )
        )
        return QKVConv.apply(
            qkv.contiguous(),
            positions,
            weight.contiguous(),
            widths,
            exchange,
            silu,
            gdp_heads,
        ), bool(gdp_heads)

    from fla.modules.causal_conv1d import causal_conv1d

    initial_state = None
    halo = exchange.fetch(qkv)
    if halo is not None:
        if context is None:
            initial_state = F.pad(halo.transpose(1, 2), (1, 0))
        else:
            # Only the first local document can inherit taps on an uneven shard.
            assert context.pre_num_conv_tokens is not None
            n = min(context.pre_num_conv_tokens, exchange.size)
            initial_state = F.pad(
                halo[:, exchange.size - n :].transpose(1, 2),
                (exchange.size + 1 - n, 0, 0, 0, 0, len(cu) - 2),
            )
    convolve = cast(Callable[..., tuple[Tensor, Tensor | None]], causal_conv1d)
    mixed, _ = convolve(
        qkv,
        weight.squeeze(1),
        activation="silu" if silu else None,
        initial_state=initial_state,
        cu_seqlens=cu,
        cu_seqlens_cpu=cpu,
    )
    return mixed.split(widths, -1), False


def gated_norm(
    out: Tensor,
    z: Tensor,
    norm: nn.RMSNorm,
    activation: str,
    *,
    gate_first: bool = False,
) -> Tensor:
    if out.is_cuda and out.dtype == z.dtype == torch.bfloat16:
        from ..kernels.attention.recurrent.gated_norm import GatedNorm

        # FLA autotunes its reduction over buckets of 65,536 head rows.
        return GatedNorm.apply(
            out.contiguous(),
            z.contiguous(),
            norm.weight.contiguous(),
            norm.eps,
            activation != "sigmoid",
            gate_first,
        ).flatten(-2)

    if gate_first:
        z = z.float().view_as(out)
        gate = z.sigmoid() if activation == "sigmoid" else F.silu(z)
        y = F.rms_norm(out.float() * gate, (out.size(-1),), eps=norm.eps)
        return (y * norm.weight.view(-1, out.size(-1))).flatten(-2).to(out.dtype)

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
        layout = contiguous_context(context_parallel)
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
        out = delta_scan(
            qkv,
            self.conv1d.weight,
            self.widths,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.head_k_dim,
            self.head_v_dim,
            packed,
            cp,
        )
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
        if current_adapter_routing() is not None:
            # Folding frozen gates into A based on the number of slots would
            # change the input gradient's reduction order.
            qkv, a, b, z = project_lora_qkv(
                x, (self.in_proj_qkv, self.in_proj_a, self.in_proj_b, self.in_proj_z)
            )
            return qkv, a, b, z
        return self.in_proj_qkv(x), self.in_proj_a(x), self.in_proj_b(x), None

    def _project_output(self, out: Tensor, z: Tensor) -> Tensor:
        # Keep the gate preactivation. Only the adapter A gradient needs the
        # normalized, gated tensor, so stop replay before the wide projection.
        if self.recompute_gate and torch.is_grad_enabled():
            adapter = bf16_adapters(self.out_proj, z.size(0) * z.size(1))
            if adapter is not None:

                def prepare(out: Tensor, z: Tensor) -> tuple[Tensor, ...]:
                    gated = self._normalize(out, z)
                    return gated, adapter.project_a(gated.flatten(0, -2))

                gated, low = checkpoint(
                    prepare,
                    out,
                    z,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    context_fn=checkpoint_adapter_context,
                )
                return adapter.project(gated.flatten(0, -2), low).view(
                    *gated.shape[:-1], -1
                )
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
