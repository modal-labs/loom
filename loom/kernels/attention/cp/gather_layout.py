"""CUDA layout copies for the KV all-gather and its reduce-scatter adjoint."""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...triton_utils import next_power_of_2


@triton.jit
def _load_kv(
    k: tl.tensor,
    v: tl.tensor,
    k_strides: tl.tuple,
    v_strides: tl.tuple,
    token: tl.tensor,
    batch: tl.tensor,
    head: tl.tensor,
    feature: tl.tensor,
    dk: tl.constexpr,
    mask: tl.tensor,
) -> tl.tensor:
    kp = batch * k_strides[0] + token * k_strides[1] + head * k_strides[2]
    vp = batch * v_strides[0] + token * v_strides[1] + head * v_strides[2]
    a = tl.load(k + kp + feature * k_strides[3], mask & (feature < dk), other=0)
    b = tl.load(v + vp + (feature - dk) * v_strides[3], mask & (feature >= dk), other=0)
    return tl.where(feature < dk, a, b)


@triton.jit
def _document_indices(
    forward: tl.tensor,
    backward: tl.tensor,
    metadata: tl.tensor,
    local: tl.tensor,
    world: tl.constexpr,
    block: tl.constexpr,
    flat: tl.constexpr,
) -> None:
    # Each CTA works on consecutive tokens of one document. The packed prefix
    # lengths change per rank and window, but each output index has one writer.
    if flat:
        # Very large packs already use one CTA per document. Address them on
        # grid.x, which permits more than 65,535 blocks.
        doc = tl.program_id(0)
        first_tile, stride = 0, 1
    else:
        doc = tl.program_id(1)
        first_tile, stride = tl.program_id(0), tl.num_programs(0)
    meta = metadata + doc * 10
    doc_start = tl.load(meta)
    chunk = tl.load(meta + 1)
    first_lo, first_hi, first_out = (
        tl.load(meta + 2),
        tl.load(meta + 3),
        tl.load(meta + 4),
    )
    last_lo, last_hi, last_out = tl.load(meta + 7), tl.load(meta + 8), tl.load(meta + 9)
    length = chunk * (2 * world)
    for tile in range(first_tile, tl.cdiv(length, block), stride):
        pos = tile * block + tl.arange(0, block)
        section = pos // chunk
        owner = tl.minimum(section, 2 * world - 1 - section)
        within = (section >= world).to(tl.int64) * chunk + pos % chunk
        wire = owner * local + doc_start // world + within
        first = first_out + pos - first_lo
        last = last_out + pos - last_lo
        in_first = (pos >= first_lo) & (pos < first_hi)
        in_last = (pos >= last_lo) & (pos < last_hi)
        tl.store(forward + first, wire, in_first)
        tl.store(forward + last, wire, in_last)
        tl.store(backward + 2 * wire, tl.where(in_first, first, -1), pos < length)
        tl.store(backward + 2 * wire + 1, tl.where(in_last, last, -1), pos < length)


def document_indices(
    metadata: Tensor, local: int, world: int, tokens: int, max_document: int
) -> tuple[Tensor, Tensor]:
    """Map packed prefix rows to wire rows and each wire row to its two contributions."""
    dtype = torch.int32 if max(world * local, tokens) < 2**31 else torch.int64
    forward = metadata.new_empty(tokens, dtype=dtype)
    backward = metadata.new_empty((world * local, 2), dtype=dtype)
    docs = metadata.size(0) // 2
    block = 128
    ctas = min(triton.cdiv(max_document, block), triton.cdiv(2048, docs))
    flat = docs > 65535
    grid = (docs,) if flat else (ctas, docs)
    with torch.cuda.device(metadata.device):
        _document_indices[grid](forward, backward, metadata, local, world, block, flat)
    return forward, backward


@triton.jit
def _gather_document_prefixes(
    source: tl.tensor,
    out: tl.tensor,
    index: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    tiles: tl.constexpr = triton.cdiv(width, block)
    token = (tl.program_id(0) // tiles).to(tl.int64)
    feature = (tl.program_id(0) % tiles) * block + tl.arange(0, block)
    src = tl.load(index + token).to(tl.int64)
    val = tl.load(source + src * width + feature, feature < width, other=0)
    tl.store(out + token * width + feature, val, feature < width)


@triton.jit
def _pack(
    k: tl.tensor,
    v: tl.tensor,
    out: tl.tensor,
    adjoint: tl.tensor,
    ks: tl.tuple,
    vs: tl.tuple,
    start: tl.tensor,
    rows: tl.tensor,
    stride: tl.constexpr,
    lengths: tl.constexpr,
    offsets: tl.constexpr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    dk: tl.constexpr,
    dv: tl.constexpr,
    block: tl.constexpr,
) -> None:
    width: tl.constexpr = batch * heads * (dk + dv)
    tiles: tl.constexpr = triton.cdiv(width, block)
    token = (tl.program_id(0) // tiles).to(tl.int64)
    i = (tl.program_id(0) % tiles) * block + tl.arange(0, block)
    b = 0 if batch == 1 else (i // (heads * (dk + dv))).to(tl.int64)
    h = (i // (dk + dv)) % heads
    d = i % (dk + dv)
    if adjoint is not None:
        # A zigzag row can receive gradients from both visible prefixes.
        first = tl.load(adjoint + token * 2).to(tl.int64)
        second = tl.load(adjoint + token * 2 + 1).to(tl.int64)
        x = _load_kv(k, v, ks, vs, first, b, h, d, dk, (i < width) & (first >= 0))
        y = _load_kv(k, v, ks, vs, second, b, h, d, dk, (i < width) & (second >= 0))
        value = x + y
    else:
        # Contiguous spans and local sends have one source row per wire row.
        row = token
        if stride:
            owner = token // stride
            local = token % stride
            for rank in tl.static_range(len(lengths)):
                src = tl.where(local < lengths[rank], offsets[rank] + local, -1)
                row = tl.where(owner == rank, src, row)
        row -= start
        valid = (i < width) & (row >= 0) & (row < rows)
        value = _load_kv(k, v, ks, vs, row, b, h, d, dk, valid)
    tl.store(out + token * width + i, value, i < width)


def gather_document_prefixes(received: Tensor, index: Tensor) -> Tensor:
    """Pack all visible KV prefixes for one varlen attention call."""
    width = received[0].numel()
    tokens = index.numel()
    block = min(1024, next_power_of_2(width))
    output = received.new_empty((tokens, *received.shape[1:]))
    with torch.cuda.device(received.device):
        _gather_document_prefixes[(tokens * triton.cdiv(width, block),)](
            received, output, index, width, block
        )
    return output


def pack(
    k: Tensor,
    v: Tensor,
    tokens: int,
    *,
    start: int = 0,
    lengths: tuple[int, ...] = (),
    adjoint: Tensor | None = None,
) -> Tensor:
    """Pack KV or its gradients directly into a rank-major collective buffer."""
    batch, rows, heads, dk = k.shape
    dv = v.size(-1)
    width = batch * heads * (dk + dv)
    block = min(1024, next_power_of_2(width))
    wire = k.new_empty((tokens, batch, heads, dk + dv))
    # Specialize only when the ranks need padding on the wire.
    uneven = lengths if lengths and min(lengths) != max(lengths) else ()
    offsets = tuple(accumulate(uneven[:-1], initial=0))
    with torch.cuda.device(k.device):
        _pack[(tokens * triton.cdiv(width, block),)](
            k,
            v,
            wire,
            adjoint,
            k.stride(),
            v.stride(),
            start,
            rows,
            max(uneven, default=0),
            uneven,
            offsets,
            batch,
            heads,
            dk,
            dv,
            block,
        )
    return wire
