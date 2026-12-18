"""CUDA layout copies for the KV all-gather and its reduce-scatter adjoint."""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...triton_utils import next_power_of_2


@triton.jit
def _global_token(
    owner: tl.tensor,
    local: tl.tensor,
    max_length: tl.tensor,
    world: tl.constexpr,
    zigzag: tl.constexpr,
    uneven: tl.constexpr,
    lengths: tl.constexpr,
    offsets: tl.constexpr,
) -> tl.tuple:
    if zigzag:
        half = max_length // 2
        first = owner * half + local
        second = (2 * world - 1 - owner) * half + (local - half)
        return tl.where(local < half, first, second), local < max_length
    elif uneven:
        start = tl.full((), 0, tl.int64)
        size = tl.full((), 0, tl.int64)
        for rank in tl.static_range(world):
            start = tl.where(owner == rank, offsets[rank], start)
            size = tl.where(owner == rank, lengths[rank], size)
        return start + local, local < size
    else:
        return owner * max_length + local, local < max_length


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
def _pack(
    k0: tl.tensor,
    v0: tl.tensor,
    k1: tl.tensor,
    v1: tl.tensor,
    out: tl.tensor,
    ks0: tl.tuple,
    vs0: tl.tuple,
    ks1: tl.tuple,
    vs1: tl.tuple,
    start0: tl.tensor,
    end0: tl.tensor,
    start1: tl.tensor,
    end1: tl.tensor,
    max_length: tl.tensor,
    world: tl.constexpr,
    zigzag: tl.constexpr,
    uneven: tl.constexpr,
    lengths: tl.constexpr,
    offsets: tl.constexpr,
    two_spans: tl.constexpr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    dk: tl.constexpr,
    dv: tl.constexpr,
    block: tl.constexpr,
) -> None:
    width: tl.constexpr = batch * heads * (dk + dv)
    tiles: tl.constexpr = triton.cdiv(width, block)
    owner = tl.program_id(1).to(tl.int64)
    local = (tl.program_id(0) // tiles).to(tl.int64)
    token, valid = _global_token(
        owner, local, max_length, world, zigzag, uneven, lengths, offsets
    )
    i = (tl.program_id(0) % tiles) * block + tl.arange(0, block)
    b = (i // (heads * (dk + dv))).to(tl.int64)
    h = (i // (dk + dv)) % heads
    d = i % (dk + dv)
    valid = valid & (i < width)
    value = _load_kv(
        k0,
        v0,
        ks0,
        vs0,
        token - start0,
        b,
        h,
        d,
        dk,
        valid & (token >= start0) & (token < end0),
    )
    if two_spans:
        # Both query chunks may contribute to the same prefix. Each destination
        # element has one writer, including zero for invisible or padded keys.
        other = _load_kv(
            k1,
            v1,
            ks1,
            vs1,
            token - start1,
            b,
            h,
            d,
            dk,
            valid & (token >= start1) & (token < end1),
        )
        value = value + other
    tl.store(out + (owner * max_length + local) * width + i, value, i < width)


@triton.jit
def _arrange(
    received: tl.tensor,
    out: tl.tensor,
    max_length: tl.tensor,
    world: tl.constexpr,
    zigzag: tl.constexpr,
    uneven: tl.constexpr,
    lengths: tl.constexpr,
    offsets: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    tiles: tl.constexpr = triton.cdiv(width, block)
    owner = tl.program_id(1).to(tl.int64)
    local = (tl.program_id(0) // tiles).to(tl.int64)
    token, valid = _global_token(
        owner, local, max_length, world, zigzag, uneven, lengths, offsets
    )
    i = (tl.program_id(0) % tiles) * block + tl.arange(0, block)
    mask = valid & (i < width)
    value = tl.load(received + (owner * max_length + local) * width + i, mask, other=0)
    tl.store(out + token * width + i, value, mask)


def _uneven_metadata(
    lengths: tuple[int, ...],
) -> tuple[bool, tuple[int, ...], tuple[int, ...]]:
    # Regular CP uses device-side arithmetic and specializes on neither rank
    # lengths nor offsets. Uneven collectives additionally compact the wire.
    if min(lengths) == max(lengths):
        return False, (), ()
    return True, lengths, tuple(accumulate(lengths[:-1], initial=0))


def pack(
    tensors: tuple[Tensor, ...],
    spans: tuple[tuple[int, int], ...],
    lengths: tuple[int, ...],
    max_length: int,
    zigzag: bool,
) -> Tensor:
    """Write one or two KV spans directly into a padded rank-major collective input."""
    k, v = tensors[:2]
    k1, v1 = tensors[-2:]
    batch, _, heads, dk = k.shape
    dv = v.size(-1)
    world = len(lengths)
    width = batch * heads * (dk + dv)
    block = min(1024, next_power_of_2(width))
    wire = k.new_empty((world * max_length, batch, heads, dk + dv))
    with torch.cuda.device(k.device):
        _pack[(max_length * triton.cdiv(width, block), world)](
            k,
            v,
            k1,
            v1,
            wire,
            k.stride(),
            v.stride(),
            k1.stride(),
            v1.stride(),
            *spans[0],
            *spans[-1],
            max_length,
            world,
            zigzag,
            *_uneven_metadata(lengths),
            len(spans) == 2,
            batch,
            heads,
            dk,
            dv,
            block,
        )
    return wire


def arrange(received: Tensor, lengths: tuple[int, ...], zigzag: bool) -> Tensor:
    """Copy wire rows to global causal order; discard collective padding."""
    max_length = max(lengths)
    width = received[0].numel()
    block = min(1024, next_power_of_2(width))
    ordered = received.new_empty((sum(lengths), *received.shape[1:]))
    with torch.cuda.device(received.device):
        _arrange[(max_length * triton.cdiv(width, block), len(lengths))](
            received,
            ordered,
            max_length,
            len(lengths),
            zigzag,
            *_uneven_metadata(lengths),
            width,
            block,
        )
    return ordered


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
def _pack_document_grads(
    k: tl.tensor,
    v: tl.tensor,
    out: tl.tensor,
    index: tl.tensor,
    ks: tl.tuple,
    vs: tl.tuple,
    heads: tl.constexpr,
    dk: tl.constexpr,
    dv: tl.constexpr,
    block: tl.constexpr,
) -> None:
    width: tl.constexpr = heads * (dk + dv)
    tiles: tl.constexpr = triton.cdiv(width, block)
    token = (tl.program_id(0) // tiles).to(tl.int64)
    i = (tl.program_id(0) % tiles) * block + tl.arange(0, block)
    a = tl.load(index + token * 2).to(tl.int64)
    b = tl.load(index + token * 2 + 1).to(tl.int64)
    h = i // (dk + dv)
    d = i % (dk + dv)
    x = _load_kv(k, v, ks, vs, a, 0, h, d, dk, (i < width) & (a >= 0))
    y = _load_kv(k, v, ks, vs, b, 0, h, d, dk, (i < width) & (b >= 0))
    tl.store(out + token * width + i, x + y, i < width)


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


def pack_document_grads(k: Tensor, v: Tensor, index: Tensor) -> Tensor:
    """Sum both packed prefix gradients directly into token-owner order."""
    _, _, heads, dk = k.shape
    dv = v.size(-1)
    width = heads * (dk + dv)
    tokens = index.size(0)
    block = min(1024, next_power_of_2(width))
    wire = k.new_empty((tokens, 1, heads, dk + dv))
    with torch.cuda.device(k.device):
        _pack_document_grads[(tokens * triton.cdiv(width, block),)](
            k, v, wire, index, k.stride(), v.stride(), heads, dk, dv, block
        )
    return wire
