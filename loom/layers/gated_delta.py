"""Packed Gated DeltaNet with context-parallel convolution and recurrent state."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..flops import FlopBatch, FlopCount
from ..kernels.attention.cp_exchange import left_halo
from .adapter_routing import checkpoint_adapter_context
from .linear import Linear, linear_flops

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
        cp = context_parallel
        batch, local, _ = hidden_states.shape
        if cp is not None:
            if packed is not None:
                raise ValueError(
                    "Pass global document boundaries in context_parallel.packed"
                )
            packed = cp.packed
            if cp.contiguous_lengths[cp.group.rank()] != local:
                raise ValueError("Local token count does not match the context shard")
        if packed is not None and (
            batch != 1
            or sum(packed.physical_lengths) != (cp.global_length if cp else local)
            or packed.cu_seqlens.device != hidden_states.device
        ):
            raise ValueError("Packed offsets must describe the complete sequence")
        qkv = self.in_proj_qkv(hidden_states)
        a, b = self.in_proj_a(hidden_states), self.in_proj_b(hidden_states)
        if cp is not None and batch > 1:
            # FLA CP operates on one packed stream at a time.
            rows = zip(qkv.split(1), a.split(1), b.split(1), strict=True)
            out = torch.cat([self._scan(x, g, beta, None, cp) for x, g, beta in rows])
        else:
            out = self._scan(qkv, a, b, packed, cp)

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

    def _scan(
        self,
        qkv: Tensor,
        a: Tensor,
        b: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        # FLA caches chunk indices by offset identity. Training cannot save
        # inference tensors for backward, even when the pack lengths match.
        inference = torch.is_inference_mode_enabled()
        context = initial_state = None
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
            # A short shard's convolution history can span multiple neighbors.
            # Only the first document can inherit taps from the preceding shard.
            taps = self.conv1d.kernel_size[0]
            halo = left_halo(qkv, taps - 1, cp)
            if halo is not None:
                assert cu is not None and context.pre_num_conv_tokens is not None
                n = min(context.pre_num_conv_tokens, taps - 1)
                initial_state = torch.nn.functional.pad(
                    halo[:, taps - 1 - n :].transpose(1, 2),
                    (taps - n, 0, 0, 0, 0, len(cu) - 2),
                )
        else:
            cu = packed.cu_seqlens if packed is not None else None
            cpu = (
                _cpu_offsets(packed.physical_lengths, inference)
                if packed is not None
                else None
            )

        convolve = cast(Callable[..., tuple[Tensor, Tensor | None]], causal_conv1d)
        mixed, _ = convolve(
            qkv,
            self.conv1d.weight.squeeze(1),
            activation="silu",
            initial_state=initial_state,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
        )
        q, k, v = mixed.split(self.widths, -1)
        out, _ = chunk_gated_delta_rule(
            q.unflatten(-1, (-1, self.head_k_dim)),
            k.unflatten(-1, (-1, self.head_k_dim)),
            v.unflatten(-1, (-1, self.head_v_dim)),
            g=a,
            beta=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
            cp_context=context,
        )
        return out

    def _gate(self, hidden_states: Tensor, out: Tensor) -> Tensor:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated

        # FLA supports bias-free RMSNorm despite its non-optional bias annotation.
        normalize = cast(Callable[..., Tensor], rms_norm_gated)
        gated = normalize(
            out,
            self.in_proj_z(hidden_states).view_as(out),
            weight=self.norm.weight,
            bias=None,
            activation=self.output_gate,
            eps=self.norm.eps,
        )
        return self.out_proj(gated.flatten(-2))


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
