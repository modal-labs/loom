"""Nemotron-H's grouped Mamba-2 state-space mixer."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.distributed._functional_collectives import all_gather_single
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom.flops import FlopBatch, FlopCount
from loom.kernels.attention.cp_exchange import left_halo
from loom.kernels.attention.gated_delta import project_with_delta
from loom.kernels.attention.short_conv import QKVConv
from loom.kernels.attention.ssd import SSD, Segments, local_segments
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.context import contiguous_context
from loom.layers.linear import (
    Linear,
    linear_flops,
    project_lora_a,
    single_bf16_adapter,
)
from loom.parallelism import context_documents

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard

    from .checkpoint import Nemotron3Config


@lru_cache(maxsize=64)
def _offsets(
    lengths: tuple[int, ...], device: torch.device, _inference: bool
) -> tuple[Tensor | None, Tensor | None]:
    if len(lengths) == 1:
        return None, None
    cpu = torch.tensor(
        tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device="cpu"
    )
    return cpu.to(device, non_blocking=True), cpu


@lru_cache(maxsize=64)
@torch.inference_mode(False)
def _conv_positions(segments: Segments, device: torch.device) -> Tensor:
    # A tap is visible when it lies inside the token's own document. The first
    # local document may have started on an earlier rank.
    rows = [torch.arange(n, dtype=torch.int32) for n in segments.lengths]
    rows[0] += segments.prefix
    return torch.cat(rows).to(device)


def _following_decay(log_decay: Tensor) -> Tensor:
    """Net decay strictly after each token (or shard) along the first dimension."""
    suffix = log_decay[1:].flip((0,)).cumsum(0).flip((0,))
    return torch.cat((suffix, torch.zeros_like(log_decay[:1]))).exp()


def _incoming_state(
    keys: Tensor,
    values: Tensor,
    decay: Tensor,
    segments: Segments,
    group: ProcessGroup,
) -> Tensor:
    # The last document on each shard contributes an affine transform of its
    # incoming state: h_out = exp(sum(decay)) * h_in + sum(B outer (dt*x)).
    # For each update the decay is accumulated strictly *after* that token.
    k, v, g = (t[:, -segments.lengths[-1] :] for t in (keys, values, decay))
    suffix = _following_decay(g.transpose(0, 1)).transpose(0, 1)
    weighted = v.float() * suffix.unsqueeze(-1)
    h = torch.einsum(
        "btgn,btghd->bghnd", k.float(), weighted.unflatten(2, (k.size(2), -1))
    )
    summary = torch.cat((h.flatten(1, 2).flatten(-2), g.sum(1).unsqueeze(-1)), -1)
    if torch.is_grad_enabled() and not summary.requires_grad:
        summary.requires_grad_()
    # Collective adjoints sum the gradients of every downstream consumer.
    summaries = all_gather_single(summary.unsqueeze(0), 0, group)
    # Empty slices on document-aligned ranks still participate in backward.
    prior = summaries[group.rank() - segments.before : group.rank()]
    weights = _following_decay(prior[..., -1])
    initial = (prior[..., :-1] * weights.unsqueeze(-1)).sum(0)
    return initial.unflatten(-1, (keys.size(-1), values.size(-1)))


def _scan(
    keys: Tensor,
    queries: Tensor,
    values: Tensor,
    decay: Tensor,
    lengths: tuple[int, ...],
    initial: Tensor | None,
) -> Tensor:
    heads = values.size(2)
    k, q = (u.repeat_interleave(heads // u.size(2), 2) for u in (keys, queries))
    if values.is_cuda:
        from fla.ops.simple_gla import chunk_simple_gla

        cu, cpu = _offsets(lengths, k.device, torch.is_inference_mode_enabled())
        scan = cast(Callable[..., tuple[Tensor, Tensor | None]], chunk_simple_gla)
        out, _ = scan(
            q,
            k,
            values,
            decay,
            scale=1.0,
            initial_state=initial,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
        )
        return out

    ys = []
    start = 0
    for length in lengths:
        state = initial if start == 0 else None
        for i in range(start, start + length):
            update = k[:, i, :, :, None] * values[:, i, :, None, :]
            state = (
                update
                if state is None
                else decay[:, i, :, None, None].exp() * state + update
            )
            ys.append((state * q[:, i, :, :, None]).sum(-2))
        start += length
    return torch.stack(ys, 1)


def _convolve(
    x: Tensor,
    conv: nn.Conv1d,
    lengths: tuple[int, ...],
    prefix: int,
    cp: ContextShard | None,
) -> Tensor:
    taps = conv.kernel_size[0]
    halo = left_halo(x, taps - 1, cp)
    history = min(prefix, taps - 1)
    initial = None
    if halo is not None:
        initial = F.pad(
            halo[:, taps - 1 - history :].transpose(1, 2), (taps - history, 0)
        )

    if x.is_cuda:
        from fla.modules.causal_conv1d import causal_conv1d

        cu, cpu = _offsets(lengths, x.device, torch.is_inference_mode_enabled())
        if initial is not None and len(lengths) > 1:
            initial = F.pad(initial, (0, 0, 0, 0, 0, len(lengths) - 1))
        convolve = cast(Callable[..., tuple[Tensor, Tensor | None]], causal_conv1d)
        mixed, _ = convolve(
            x,
            conv.weight.squeeze(1),
            bias=conv.bias,
            activation="silu",
            initial_state=initial,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
        )
        return mixed

    outputs = []
    for i, row in enumerate(x.transpose(1, 2).split(lengths, 2)):
        if i == 0 and initial is not None:
            row = torch.cat((initial[:, :, 1:], row), -1)
        else:
            row = F.pad(row, (taps - 1, 0))
        outputs.append(F.conv1d(row, conv.weight, conv.bias, groups=x.size(-1)))
    return F.silu(torch.cat(outputs, -1).transpose(1, 2))


class Mamba2(nn.Module):
    recompute_gate = False

    def __init__(self, config: Nemotron3Config) -> None:
        super().__init__()
        self.heads, self.head_dim = config.mamba_num_heads, config.mamba_head_dim
        self.groups, self.state = config.n_groups, config.ssm_state_size
        if self.heads % self.groups or config.mamba_hidden_act not in ("silu", "swish"):
            raise ValueError(
                "Mamba-2 needs SiLU and groups evenly dividing the head count"
            )
        self.width = self.heads * self.head_dim
        self.channels = self.width + 2 * self.groups * self.state
        self.dt_limit = config.time_step_limit
        self.in_proj = Linear(
            config.hidden_size,
            self.width + self.channels + self.heads,
            bias=config.mamba_proj_bias,
        )
        self.conv1d = nn.Conv1d(
            self.channels,
            self.channels,
            config.conv_kernel,
            groups=self.channels,
            bias=config.use_conv_bias,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.heads))
        self.A_log = nn.Parameter(
            torch.arange(1, self.heads + 1, dtype=torch.float32).log()
        )
        self.D = nn.Parameter(torch.ones(self.heads, dtype=torch.float32))
        self.norm = nn.RMSNorm(self.width, eps=config.layer_norm_epsilon)
        self.out_proj = Linear(
            self.width, config.hidden_size, bias=config.mamba_proj_bias
        )

    def forward(
        self,
        x: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        with contiguous_context(context_parallel) as layout:
            x = layout.to_contiguous(x)
            cp = layout.shard
            documents = context_documents(x, packed, cp)
            lengths = (
                documents.physical_lengths
                if documents
                else (cp.global_length if cp else x.size(1),)
            )
            segments = Segments(lengths)
            if cp is not None and cp.group.size() > 1:
                widths = cp.contiguous_lengths
                segments = local_segments(lengths, widths, cp.group.rank())
                # Every rank can skip the collectives when all splits coincide
                # with physical document boundaries.
                ends = set(accumulate(lengths))
                if all(n in ends for n in accumulate(widths)):
                    cp = None
            else:
                cp = None
            scan = self._fused if self._fusable(x) else self._reference
            return layout.restore(scan(x, segments, cp))

    def _fusable(self, x: Tensor) -> bool:
        # The fused kernels treat the convolution, skip and norm gain as constants.
        frozen = self.conv1d.weight, self.conv1d.bias, self.D, self.norm.weight
        return (
            x.is_cuda
            and x.size(0) == 1
            and not torch.is_autocast_enabled("cuda")
            and not any(p is not None and p.requires_grad for p in frozen)
            and self.conv1d.kernel_size[0] <= 8
            and self.width % 128 == 0
            and self.groups * self.state % 128 == 0
        )

    def _steps(self, raw_dt: Tensor) -> tuple[Tensor, Tensor]:
        dt = F.softplus(raw_dt.float() + self.dt_bias.float()).clamp(*self.dt_limit)
        return dt, -dt * self.A_log.float().exp()

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sizes = self.width, self.channels, self.heads
        adapter = (
            single_bf16_adapter(self.in_proj) if x.dtype == torch.bfloat16 else None
        )
        if adapter is None:
            z, xbc, raw_dt = self.in_proj(x).split(sizes, -1)
            return z.contiguous(), xbc.contiguous(), raw_dt
        # Separate products leave the gate and the convolution input contiguous.
        # The three low-rank updates share one down-projection.
        weight, down, up = adapter
        low = project_lora_a(x, down)
        (wz, wx, wt), (uz, ux, ut) = weight.split(sizes), up.split(sizes)
        return (
            project_with_delta(x, wz, F.linear(low, uz)),
            project_with_delta(x, wx, F.linear(low, ux)),
            F.linear(x, wt) + F.linear(low, ut),
        )

    def _fused(self, x: Tensor, segments: Segments, cp: ContextShard | None) -> Tensor:
        z, xbc, raw_dt = self._project(x)
        if cp is not None and torch.is_grad_enabled() and not xbc.requires_grad:
            # A rank holding only frozen adapters still joins the reverse exchanges.
            xbc = xbc.requires_grad_()
        state = self.groups * self.state
        v, b, c = QKVConv.apply(
            xbc,
            _conv_positions(segments, x.device),
            self.conv1d.weight,
            (self.width, state, state),
            cp,
            self.conv1d.bias,
        )
        frozen = (
            self.D,
            self.norm.weight,
            segments,
            cp.group if cp is not None else None,
            self.groups,
            self.norm.eps,
        )
        adapter = (
            single_bf16_adapter(self.out_proj) if x.dtype == torch.bfloat16 else None
        )
        if adapter is None:
            return self.out_proj(
                SSD.apply(v, b, c, *self._steps(raw_dt), z, None, *frozen)
            )
        # Only the adapter's weight gradient needs the normalized stream, which
        # the scan rebuilds. Nothing here retains it.
        weight, down, up = adapter
        out, low = SSD.apply(v, b, c, *self._steps(raw_dt), z, down, *frozen)
        return project_with_delta(out, weight, F.linear(low, up))

    def _reference(
        self, x: Tensor, segments: Segments, cp: ContextShard | None
    ) -> Tensor:
        """Differentiable in every parameter, on any device and batch size."""
        lengths = segments.lengths
        z, xbc, raw_dt = self.in_proj(x).split(
            (self.width, self.channels, self.heads), -1
        )
        mixed = _convolve(xbc, self.conv1d, lengths, segments.prefix, cp)
        v, b, c = mixed.split(
            (self.width, self.groups * self.state, self.groups * self.state), -1
        )
        v = v.unflatten(-1, (self.heads, self.head_dim))
        b, c = (t.unflatten(-1, (self.groups, self.state)) for t in (b, c))
        dt, decay = self._steps(raw_dt)
        values = (v * dt.unsqueeze(-1)).to(v.dtype)
        initial = (
            _incoming_state(b, values, decay, segments, cp.group)
            if cp is not None
            else None
        )

        if initial is not None and len(lengths) > 1:
            # Only the first document can inherit a state. Avoid allocating a
            # full heads × state × head_dim initial tensor for every short doc.
            n = lengths[0]
            args = b, c, values, decay
            y = torch.cat(
                (
                    _scan(*(t[:, :n] for t in args), (n,), initial),
                    _scan(*(t[:, n:] for t in args), lengths[1:], None),
                ),
                1,
            )
        else:
            y = _scan(b, c, values, decay, lengths, initial)
        if self.recompute_gate and torch.is_grad_enabled():
            return checkpoint(
                self._output,
                y,
                v,
                z,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=checkpoint_adapter_context,
            )
        return self._output(y, v, z)

    def _output(self, y: Tensor, v: Tensor, z: Tensor) -> Tensor:
        # The grouped RMS is taken *after* the SiLU gate, across several heads.
        y = (y.float() + v.float() * self.D.float()[:, None]).flatten(-2)
        gated = (y * F.silu(z.float())).unflatten(-1, (self.groups, -1))
        norm = F.rms_norm(gated, (gated.size(-1),), eps=self.norm.eps)
        return self.out_proj((norm.flatten(-2) * self.norm.weight.float()).to(z.dtype))


def mamba_flops(
    config: Nemotron3Config, batch: FlopBatch, input_grad: bool
) -> FlopCount:
    heads, dim = config.mamba_num_heads, config.mamba_head_dim
    width = heads * dim
    channels = width + 2 * config.n_groups * config.ssm_state_size
    rank = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
    total = linear_flops(
        batch,
        config.hidden_size,
        width + channels + heads,
        input_grad=input_grad,
        rank=rank,
    )
    grad = bool(total.backward)
    total += batch.gemm(
        batch.tokens,
        channels,
        config.conv_kernel,
        input_grad=grad,
        weight_grad=batch.train_base,
    )
    # Outer-product state update and state readout at every token.
    work = 4 * batch.tokens * width * config.ssm_state_size
    total += FlopCount(forward=work, backward_activation=2 * work if grad else 0)
    return total + linear_flops(
        batch, width, config.hidden_size, input_grad=grad, rank=rank
    )
