"""Mamba-2 state-space scan with grouped keys, packed documents and CP state exchange."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed._functional_collectives import wait_tensor
from triton.runtime.jit import JITFunction

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

CHUNK = 64
_LOG2E = 1.4426950408889634
# One launch config for FLA's chunk kernels, whose own sweeps cost minutes
# per new shape.
_TILE = 128
_LAUNCH = {"num_warps": 4, "num_stages": 3}

Layout = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class Segments:
    """Document pieces on one contiguous shard and the ranks sharing their state."""

    lengths: tuple[int, ...]
    # Tokens of the first local document held by earlier ranks.
    prefix: int = 0
    # Ranks that the first document enters from, and that the last one continues to.
    before: int = 0
    after: int = 0


@lru_cache(maxsize=64)
def local_segments(
    documents: tuple[int, ...], widths: tuple[int, ...], rank: int
) -> Segments:
    """Cut the global documents at one rank's contiguous shard."""
    ranks = tuple(accumulate(widths, initial=0))
    docs = tuple(accumulate(documents, initial=0))
    start, end = ranks[rank : rank + 2]
    first, last = bisect_right(docs, start) - 1, bisect_left(docs, end)
    cuts = (start, *docs[first + 1 : last], end)
    return Segments(
        tuple(b - a for a, b in zip(cuts, cuts[1:])),
        start - docs[first],
        rank - bisect_right(ranks, docs[first]) + 1,
        bisect_left(ranks, docs[last]) - rank - 1,
    )


@lru_cache(maxsize=64)
def _layout(lengths: tuple[int, ...], device: torch.device) -> Layout | None:
    """Sequence offsets, FLA's (sequence, chunk) pairs and first chunk per sequence."""
    if len(lengths) == 1:
        return None
    counts = [triton.cdiv(n, CHUNK) for n in lengths]
    rows = (
        tuple(accumulate(lengths, initial=0)),
        tuple(accumulate(counts, initial=0)),
    )
    pairs = [(i, j) for i, n in enumerate(counts) for j in range(n)]
    offsets, starts = torch.tensor(rows, dtype=torch.int32).to(device)
    return offsets, torch.tensor(pairs, dtype=torch.int32).to(device), starts


@triton.jit
def _step_scale(
    V: tl.tensor,
    Dt: tl.tensor,
    Out: tl.tensor,
    DY: tl.tensor,
    Skip: tl.tensor,
    DDt: tl.tensor,
    tokens: tl.tensor,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # Forward writes V * dt. Backward turns d(V * dt) into dV in place, adds
    # the skip connection's share of dY and reduces the step gradient.
    head = tl.program_id(1)
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = (row < tokens)[:, None] & (col < DIM)[None, :]
    idx = (row * HEADS + head)[:, None] * DIM + col[None, :]
    dt = tl.load(Dt + row * HEADS + head, row < tokens, 0.0)[:, None]
    x = tl.load(V + idx, mask, 0.0).to(tl.float32)
    if DDt is None:
        tl.store(Out + idx, x * dt, mask)
    else:
        grad = tl.load(Out + idx, mask, 0.0).to(tl.float32)
        tl.store(DDt + row * HEADS + head, tl.sum(grad * x, axis=1), row < tokens)
        dy = tl.load(DY + idx, mask, 0.0).to(tl.float32)
        tl.store(Out + idx, grad * dt + dy * tl.load(Skip + head).to(tl.float32), mask)


@triton.jit
def _chunk_sum(
    X: tl.tensor,
    Out: tl.tensor,
    Offsets: tl.tensor,
    Chunks: tl.tensor,
    tokens: tl.tensor,
    scale: tl.tensor,
    HEADS: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    REVERSE: tl.constexpr,
) -> None:
    # Running sum inside each chunk of each sequence, from either end.
    chunk = tl.program_id(0).to(tl.int64)
    bos = chunk * 0
    length = bos + tokens
    if Chunks is not None:
        seq = tl.load(Chunks + chunk * 2).to(tl.int64)
        chunk = tl.load(Chunks + chunk * 2 + 1).to(tl.int64)
        bos = tl.load(Offsets + seq).to(tl.int64)
        length = tl.load(Offsets + seq + 1).to(tl.int64) - bos
    step = tl.arange(0, BT)
    if REVERSE:
        step = BT - 1 - step
    o_t = chunk * BT + step
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = (o_t < length)[:, None] & (head < HEADS)[None, :]
    idx = (bos + o_t)[:, None] * HEADS + head[None, :]
    x = tl.load(X + idx, mask, 0.0)
    tl.store(Out + idx, tl.cumsum(x, axis=0) * scale, mask)


@triton.jit(do_not_specialize=["tokens", "sequences"])
def _carry(
    Keys: tl.tensor,
    Values: tl.tensor,
    Decay: tl.tensor,
    States: tl.tensor,
    Initial: tl.tensor,
    Final: tl.tensor,
    Offsets: tl.tensor,
    Starts: tl.tensor,
    tokens: tl.tensor,
    sequences: tl.tensor,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
) -> None:
    # FLA's chunk state recurrence, with one key per group of value heads.
    # Only the first sequence can enter with a state and only the last leaves one.
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(K, BK) * tl.cdiv(V, BV)
    o_k = pid % tl.cdiv(K, BK) * BK + tl.arange(0, BK)
    o_v = pid // tl.cdiv(K, BK) % tl.cdiv(V, BV) * BV + tl.arange(0, BV)
    seq, head = pid // tiles // HEADS, pid // tiles % HEADS
    key = head // (HEADS // GROUPS)
    if Offsets is not None:
        bos = tl.load(Offsets + seq).to(tl.int64)
        length = tl.load(Offsets + seq + 1).to(tl.int64) - bos
        first = tl.load(Starts + seq).to(tl.int64)
    else:
        bos = seq * tokens
        length = bos + tokens
        first = seq

    mask = (o_k[:, None] < K) & (o_v[None, :] < V)
    cell = head * K * V + o_k[:, None] * V + o_v[None, :]
    state = tl.zeros((BK, BV), tl.float32)
    if Initial is not None:
        if seq == 0:
            state = tl.load(Initial + cell, mask, 0.0).to(tl.float32)
    for i in range(tl.cdiv(length, BT)):
        o_t = (i * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < length
        if States is not None:
            tl.store(
                States + (first + i) * HEADS * K * V + cell,
                state.to(States.dtype.element_ty),
                mask,
            )
        row = bos + o_t
        k = tl.load(
            Keys + (row[None, :] * GROUPS + key) * K + o_k[:, None],
            (o_k[:, None] < K) & m_t[None, :],
            0.0,
        )
        v = tl.load(
            Values + (row[:, None] * HEADS + head) * V + o_v[None, :],
            m_t[:, None] & (o_v[None, :] < V),
            0.0,
        )
        last = tl.minimum((i + 1) * BT, length) - 1
        g_last = tl.load(Decay + (bos + last) * HEADS + head)
        g = tl.load(Decay + row * HEADS + head, m_t, 0.0)
        state *= tl.math.exp2(g_last)
        v = (v * tl.math.exp2(g_last - g)[:, None]).to(v.dtype)
        state = tl.dot(k, v, state)
    if Final is not None:
        if seq == sequences - 1:
            tl.store(Final + cell, state, mask)


@triton.jit(do_not_specialize=["tokens", "sequences"])
def _carry_grad(
    Queries: tl.tensor,
    DOut: tl.tensor,
    Decay: tl.tensor,
    DStates: tl.tensor,
    DFinal: tl.tensor,
    DInitial: tl.tensor,
    Offsets: tl.tensor,
    Starts: tl.tensor,
    tokens: tl.tensor,
    sequences: tl.tensor,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
) -> None:
    # The adjoint recurrence. Each stored entry is the gradient of the state
    # leaving a chunk, which FLA's chunk kernels turn into token gradients.
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(K, BK) * tl.cdiv(V, BV)
    o_k = pid % tl.cdiv(K, BK) * BK + tl.arange(0, BK)
    o_v = pid // tl.cdiv(K, BK) % tl.cdiv(V, BV) * BV + tl.arange(0, BV)
    seq, head = pid // tiles // HEADS, pid // tiles % HEADS
    key = head // (HEADS // GROUPS)
    if Offsets is not None:
        bos = tl.load(Offsets + seq).to(tl.int64)
        length = tl.load(Offsets + seq + 1).to(tl.int64) - bos
        first = tl.load(Starts + seq).to(tl.int64)
    else:
        bos = seq * tokens
        length = bos + tokens
        first = seq

    mask = (o_k[:, None] < K) & (o_v[None, :] < V)
    cell = head * K * V + o_k[:, None] * V + o_v[None, :]
    state = tl.zeros((BK, BV), tl.float32)
    if DFinal is not None:
        if seq == sequences - 1:
            state = tl.load(DFinal + cell, mask, 0.0).to(tl.float32)
    for i in range(tl.cdiv(length, BT) - 1, -1, -1):
        o_t = (i * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < length
        if DStates is not None:
            tl.store(
                DStates + (first + i) * HEADS * K * V + cell,
                state.to(DStates.dtype.element_ty),
                mask,
            )
        row = bos + o_t
        q = tl.load(
            Queries + (row[None, :] * GROUPS + key) * K + o_k[:, None],
            (o_k[:, None] < K) & m_t[None, :],
            0.0,
        )
        do = tl.load(
            DOut + (row[:, None] * HEADS + head) * V + o_v[None, :],
            m_t[:, None] & (o_v[None, :] < V),
            0.0,
        )
        last = tl.minimum((i + 1) * BT, length) - 1
        g_last = tl.load(Decay + (bos + last) * HEADS + head)
        g = tl.load(Decay + row * HEADS + head, m_t, 0.0)
        q = (q * tl.math.exp2(g)[None, :]).to(q.dtype)
        state *= tl.math.exp2(g_last)
        state = tl.dot(q, do.to(q.dtype), state)
    if DInitial is not None:
        if seq == 0:
            tl.store(DInitial + cell, state, mask)


@triton.jit
def _gate(
    Y: tl.tensor,
    V: tl.tensor,
    Z: tl.tensor,
    Skip: tl.tensor,
    Gain: tl.tensor,
    Out: tl.tensor,
    DY: tl.tensor,
    DZ: tl.tensor,
    tokens: tl.tensor,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # (y + D v) silu(z), then RMSNorm over one group of heads. A whole group
    # stays in registers, so backward rebuilds the FP32 stream instead of saving it.
    group = tl.program_id(1)
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < WIDTH
    mask = (row < tokens)[:, None] & live[None, :]
    channel = group * WIDTH + col
    idx = row[:, None] * (WIDTH * GROUPS) + channel[None, :]
    z = tl.load(Z + idx, mask, 0.0).to(tl.float32)
    skip = tl.load(Skip + channel // DIM, live, 0.0).to(tl.float32)[None, :]
    state = tl.load(Y + idx, mask, 0.0).to(tl.float32)
    state += tl.load(V + idx, mask, 0.0).to(tl.float32) * skip
    gain = tl.load(Gain + channel, live, 0.0).to(tl.float32)[None, :]
    sig = tl.sigmoid(z)
    gated = state * z * sig
    inv = tl.rsqrt(tl.sum(gated * gated, axis=1) / WIDTH + EPS)[:, None]
    if DY is None:
        tl.store(Out + idx, gated * inv * gain, mask)
    else:
        grad = tl.load(Out + idx, mask, 0.0).to(tl.float32) * gain
        mean = tl.sum(grad * gated, axis=1)[:, None] / WIDTH
        dgated = (grad - gated * mean * inv * inv) * inv
        tl.store(DY + idx, dgated * z * sig, mask)
        tl.store(DZ + idx, dgated * state * sig * (1.0 + z * (1.0 - sig)), mask)


def _scale(v: Tensor, dt: Tensor) -> Tensor:
    _, tokens, heads, dim = v.shape
    out = torch.empty_like(v)
    _step_scale[(triton.cdiv(tokens, 16), heads)](
        v, dt, out, None, None, None, tokens, heads, dim, 16, next_power_of_2(dim)
    )
    return out


def _carry_tiles(keys: int, dim: int) -> tuple[int, int]:
    return min(64, next_power_of_2(keys)), min(64, next_power_of_2(dim))


def _states(
    keys: Tensor,
    values: Tensor,
    decay: Tensor,
    layout: Layout | None,
    initial: Tensor | None,
    *,
    store: torch.dtype | None,
    final: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    _, tokens, heads, dim = values.shape
    groups, k = keys.shape[2:]
    offsets, chunks, starts = layout or (None, None, None)
    count = triton.cdiv(tokens, CHUNK) if chunks is None else len(chunks)
    sequences = 1 if offsets is None else len(offsets) - 1
    states = values.new_empty((1, count, heads, k, dim), dtype=store) if store else None
    last = values.new_empty((heads, k, dim), dtype=torch.float32) if final else None
    bk, bv = _carry_tiles(k, dim)
    grid = (triton.cdiv(k, bk) * triton.cdiv(dim, bv) * sequences * heads,)
    _carry[grid](
        keys,
        values,
        decay,
        states,
        initial,
        last,
        offsets,
        starts,
        tokens,
        sequences,
        heads,
        groups,
        k,
        dim,
        CHUNK,
        bk,
        bv,
        num_warps=4,
    )
    return states, last


def _state_grads(
    queries: Tensor,
    dout: Tensor,
    decay: Tensor,
    layout: Layout | None,
    dfinal: Tensor | None,
    *,
    store: bool,
    initial: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    _, tokens, heads, dim = dout.shape
    groups, k = queries.shape[2:]
    offsets, chunks, starts = layout or (None, None, None)
    count = triton.cdiv(tokens, CHUNK) if chunks is None else len(chunks)
    sequences = 1 if offsets is None else len(offsets) - 1
    shape = (heads, k, dim)
    dstates = decay.new_empty((1, count, *shape)) if store else None
    dinitial = decay.new_empty(shape) if initial else None
    bk, bv = _carry_tiles(k, dim)
    grid = (triton.cdiv(k, bk) * triton.cdiv(dim, bv) * sequences * heads,)
    _carry_grad[grid](
        queries,
        dout,
        decay,
        dstates,
        dfinal,
        dinitial,
        offsets,
        starts,
        tokens,
        sequences,
        heads,
        groups,
        k,
        dim,
        CHUNK,
        bk,
        bv,
        num_warps=4,
    )
    return dstates, dinitial


def _count(layout: Layout | None, tokens: int) -> int:
    return triton.cdiv(tokens, CHUNK) if layout is None else len(layout[1])


def _chunk_cumsum(
    x: Tensor, layout: Layout | None, scale: float = 1.0, *, reverse: bool = False
) -> Tensor:
    tokens, heads = x.shape[1:]
    offsets, chunks, _ = layout or (None, None, None)
    out = torch.empty_like(x)
    _chunk_sum[(_count(layout, tokens), triton.cdiv(heads, 16))](
        x, out, offsets, chunks, tokens, scale, heads, CHUNK, 16, reverse
    )
    return out


def _untuned(kernel: Any) -> Any:
    """An FLA kernel behind its heuristics and tuning sweep."""
    while not isinstance(kernel, JITFunction):
        kernel = kernel.fn
    return kernel


def _tile(size: int) -> int:
    return min(max(next_power_of_2(size), 16), _TILE)


def _readout(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    states: Tensor,
    log2: Tensor,
    layout: Layout | None,
) -> Tensor:
    from fla.ops.common.chunk_o import chunk_fwd_kernel_o

    _, tokens, heads, dim = values.shape
    groups, k = keys.shape[2:]
    offsets, chunks, _ = layout or (None, None, None)
    out = torch.empty_like(values)
    grid = (triton.cdiv(dim, 64) * _count(layout, tokens), heads)
    _untuned(chunk_fwd_kernel_o)[grid](
        q=queries, k=keys, v=values, h=states, g=log2, g_gamma=None, o=out,
        cu_seqlens=offsets, chunk_indices=chunks, scale=1.0, T=tokens,
        H=groups, HV=heads, K=k, V=dim, BT=CHUNK, BK=64, BV=64,
        USE_G=True, USE_G_GAMMA=False, STATE_V_FIRST=False,
        IS_VARLEN=offsets is not None, **_LAUNCH,
    )  # fmt: skip
    return out


def _token_grads(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    dout: Tensor,
    states: Tensor,
    dstates: Tensor,
    log2: Tensor,
    layout: Layout | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Gradients of queries, keys, scaled values and the chunk-local log decay."""
    from fla.ops.common.chunk_o import chunk_bwd_kernel_dqkwg, chunk_bwd_kernel_dv

    _, tokens, heads, dim = values.shape
    groups, k = keys.shape[2:]
    offsets, chunks, _ = layout or (None, None, None)
    count = _count(layout, tokens)
    bk, bv = _tile(k), _tile(dim)
    shared: dict[str, Any] = dict(
        q=queries, k=keys, g=log2, g_gamma=None, do=dout, dh=dstates,
        cu_seqlens=offsets, chunk_indices=chunks, scale=1.0, T=tokens,
        H=groups, HV=heads, K=k, V=dim, BT=CHUNK, BK=bk, BV=bv,
        USE_G=True, USE_G_GAMMA=False, STATE_V_FIRST=False,
        IS_VARLEN=offsets is not None, **_LAUNCH,
    )  # fmt: skip
    # The kernel writes key gradients per value head and decay gradients per key tile.
    dq, dk = (keys.new_empty(1, tokens, heads, k) for _ in range(2))
    dg = log2.new_empty(triton.cdiv(k, bk), *log2.shape)
    _untuned(chunk_bwd_kernel_dqkwg)[(triton.cdiv(k, bk) * count, heads)](
        v=values, h=states, dq=dq, dk=dk, dw=None, dv=None, dg=dg, B=1,
        USE_DW=False, **shared,
    )  # fmt: skip
    dv = torch.empty_like(dout)
    _untuned(chunk_bwd_kernel_dv)[(triton.cdiv(dim, bv) * count, heads)](
        dv=dv, **shared
    )
    fold = (1, tokens, groups, heads // groups, k)
    return dq.view(fold).sum(3), dk.view(fold).sum(3), dv, dg.sum(0)


def _run_gate(
    y: Tensor,
    v: Tensor,
    z: Tensor,
    skip: Tensor,
    gain: Tensor,
    groups: int,
    eps: float,
    grad: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    tokens, channels = z.shape[1:]
    width = channels // groups
    block = next_power_of_2(width)
    rows = max(1, 2048 // block)
    out = torch.empty_like(z)
    dz = torch.empty_like(z) if grad is not None else None
    _gate[(triton.cdiv(tokens, rows), groups)](
        y,
        v,
        z,
        skip,
        gain,
        out if grad is None else grad,
        None if grad is None else out,
        dz,
        tokens,
        width,
        groups,
        channels // skip.numel(),
        eps,
        rows,
        block,
        num_warps=4,
    )
    return out, dz


def _gather(x: Tensor, group: ProcessGroup) -> Tensor:
    out = torch.ops._c10d_functional.all_gather_into_tensor(
        x, group.size(), group.group_name
    )
    return wait_tensor(out).view(group.size(), -1)


class _SSDContext(
    FunctionCtx[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
    ]
):
    segments: Segments
    group: ProcessGroup | None
    groups: int
    eps: float
    totals: Tensor | None


class SSD(Function):
    """Grouped Mamba-2 scan, skip, SiLU gate and group RMSNorm with frozen gains.

    v and z are [1, T, heads * dim], b and c are [1, T, groups * state], and the
    step and its log decay are FP32 [1, T, heads]. With a LoRA down-projection
    the function also returns its output, so nothing downstream retains the
    normalized stream. A process group shares document state between CP ranks.
    """

    @staticmethod
    def forward(
        ctx: _SSDContext,
        v: Tensor,
        b: Tensor,
        c: Tensor,
        dt: Tensor,
        decay: Tensor,
        z: Tensor,
        down: Tensor | None,
        skip: Tensor,
        gain: Tensor,
        segments: Segments,
        group: ProcessGroup | None,
        groups: int,
        eps: float,
    ) -> Tensor | tuple[Tensor, Tensor]:
        tokens, heads = dt.shape[1:]
        if v.size(0) != 1 or sum(segments.lengths) != tokens:
            raise ValueError("Expected one packed row matching the local segments")
        layout = _layout(segments.lengths, v.device)
        keys, queries = (t.view(1, tokens, groups, -1) for t in (b, c))
        values = _scale(v.view(1, tokens, heads, -1), dt)
        log2 = _chunk_cumsum(decay, layout, _LOG2E)

        initial = None
        ctx.totals = None
        if group is not None:
            # Every rank publishes how its last document transforms an incoming
            # state: h_out = exp(sum(decay)) * h_in + (state scanned from zero).
            cells = values.size(-1) * keys.size(-1) * heads
            summary = decay.new_zeros(cells + heads)
            if segments.after:
                tail = slice(tokens - segments.lengths[-1], tokens)
                _, last = _states(
                    keys[:, tail], values[:, tail], log2[:, tail], None, None,
                    store=None, final=True,
                )  # fmt: skip
                assert last is not None
                summary[:cells] = last.flatten()
                summary[cells:] = decay[0, tail].sum(0)
            gathered = _gather(summary, group)
            # Views would keep every rank's state alive until backward.
            ctx.totals = gathered[:, cells:].clone()
            rank = group.rank()
            for row in gathered[rank - segments.before : rank]:
                scanned = row[:cells].view(heads, -1)
                initial = (
                    scanned.clone()
                    if initial is None
                    else initial * row[cells:].exp()[:, None] + scanned
                )

        states, _ = _states(keys, values, log2, layout, initial, store=values.dtype)
        assert states is not None
        y = _readout(queries, keys, values, states, log2, layout).view_as(v)
        del states, values
        out, _ = _run_gate(y, v, z, skip, gain, groups, eps)
        ctx.segments, ctx.group, ctx.groups, ctx.eps = segments, group, groups, eps
        ctx.save_for_backward(v, b, c, dt, log2, z, down, skip, gain, y, initial)
        if down is None:
            return out
        return out, torch.nn.functional.linear(out, down)

    @staticmethod
    def backward(
        ctx: _SSDContext, dout: Tensor, dlow: Tensor | None = None
    ) -> tuple[Tensor | None, ...]:
        v, b, c, dt, log2, z, down, skip, gain, y, initial = ctx.saved_tensors
        segments, group, groups = ctx.segments, ctx.group, ctx.groups
        tokens, heads = dt.shape[1:]
        ddown = None
        if down is not None and dlow is not None:
            # Rebuild the normalized stream only for the adapter's weight gradient.
            out, _ = _run_gate(y, v, z, skip, gain, groups, ctx.eps)
            rows = dlow.flatten(0, 1)
            ddown = rows.T @ out.flatten(0, 1)
            dout = torch.addmm(dout.flatten(0, 1), rows, down).view_as(dout)
            del out
        dy, dz = _run_gate(y, v, z, skip, gain, groups, ctx.eps, dout.contiguous())

        layout = _layout(segments.lengths, v.device)
        keys, queries = (t.view(1, tokens, groups, -1) for t in (b, c))
        v4 = v.view(1, tokens, heads, -1)
        dy4 = dy.view_as(v4)
        values = _scale(v4, dt)
        dfinal = None
        if group is not None:
            assert ctx.totals is not None
            # The mirror of forward: publish the gradient that this rank's
            # outputs send into its incoming state, then chain what later
            # ranks return through their documents' total decay.
            cells = values.size(-1) * keys.size(-1) * heads
            wire = log2.new_zeros(cells)
            if segments.before:
                head = slice(0, segments.lengths[0])
                _, entering = _state_grads(
                    queries[:, head], dy4[:, head], log2[:, head], None, None,
                    store=False, initial=True,
                )  # fmt: skip
                assert entering is not None
                wire = entering.flatten()
            gathered = _gather(wire, group)
            for i in range(group.rank() + segments.after, group.rank(), -1):
                grad = gathered[i].view(heads, -1)
                dfinal = (
                    grad
                    if dfinal is None
                    else grad + ctx.totals[i].exp()[:, None] * dfinal
                )

        states, _ = _states(keys, values, log2, layout, initial, store=torch.float32)
        dstates, _ = _state_grads(queries, dy4, log2, layout, dfinal, store=True)
        assert states is not None and dstates is not None
        dc, db, dvalues, dlog = _token_grads(
            queries, keys, values, dy4, states, dstates, log2, layout
        )
        del states, dstates, values
        ddecay = _chunk_cumsum(dlog, layout, reverse=True)
        ddt = torch.empty_like(dt)
        dim = v4.size(-1)
        _step_scale[(triton.cdiv(tokens, 16), heads)](
            v4, dt, dvalues, dy4, skip, ddt, tokens, heads, dim, 16,
            next_power_of_2(dim),
        )  # fmt: skip
        return (
            dvalues.view_as(v),
            db.view_as(b),
            dc.view_as(c),
            ddt,
            ddecay,
            dz,
            ddown,
            *(None,) * 6,
        )
