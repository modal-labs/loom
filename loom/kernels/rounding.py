"""Stateless Philox4x32-10 draws for stochastic rounding.

A microbatch supplies the seed, a named operation selects a key, and each
element indexes the stream directly. No cast consumes another cast's draws.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass
from enum import IntEnum, unique
from hashlib import blake2b
from math import prod
from operator import index
from secrets import randbits
from typing import Self, SupportsIndex

import torch
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1


# Philox counter layout: [rank:16 | operation:8 | block:40].
_BLOCK_BITS = 40


@unique
class RoundingStream(IntEnum):
    STANDALONE = 0
    ADJOINT = 0x10
    EXPERT_GRAD = 0x11
    LINEAR_GRAD = 0x12
    WIRE = 0x20
    BF16_GRAD = 0x30


if triton is not None:

    @triton.jit
    def _derive(
        Input: tl.tensor, Output: tl.tensor, site: tl.tensor, offset: tl.tensor
    ) -> None:
        tl.store(Output, tl.load(Input) ^ site.to(tl.uint64))
        tl.store(Output + 1, tl.load(Input + 1) | offset.to(tl.uint64))

    @triton.jit
    def _uniform(
        Draws: tl.tensor, Out: tl.tensor, n: tl.tensor, BLOCK: tl.constexpr
    ) -> None:
        block = tl.program_id(0).to(tl.uint64) * BLOCK + tl.arange(0, BLOCK)
        seed = tl.load(Draws)
        counter = tl.load(Draws + 1) + block
        a, b, c, d = tl.randint4x(seed, counter, n_rounds=10)
        offsets = block * 4
        tl.store(
            Out + offsets, (a >> 8).to(tl.float32) * 5.960464477539063e-08, offsets < n
        )
        tl.store(
            Out + offsets + 1,
            (b >> 8).to(tl.float32) * 5.960464477539063e-08,
            offsets + 1 < n,
        )
        tl.store(
            Out + offsets + 2,
            (c >> 8).to(tl.float32) * 5.960464477539063e-08,
            offsets + 2 < n,
        )
        tl.store(
            Out + offsets + 3,
            (d >> 8).to(tl.float32) * 5.960464477539063e-08,
            offsets + 3 < n,
        )


def _unsigned64(value: SupportsIndex, name: str) -> int:
    value = index(value)
    if not 0 <= value <= _MASK64:
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    return value


def _cpu_uniform(seed: int, offset: int, n: int) -> Tensor:
    # torch.int64 multiplication retains the low 64 product bits. Masking the
    # arithmetic right shift below extracts the high half of a 32x32 product.
    signed_offset = offset if offset < (1 << 63) else offset - (1 << 64)
    block = torch.arange((n + 3) // 4, dtype=torch.int64, device="cpu") + signed_offset
    a, b = block & _MASK32, (block >> 32) & _MASK32
    c = d = torch.zeros_like(a)
    k0, k1 = seed & _MASK32, seed >> 32
    for _ in range(10):
        p0, p1 = a * 0xD2511F53, c * 0xCD9E8D57
        a, b, c, d = (
            ((p1 >> 32) & _MASK32) ^ b ^ k0,
            p1 & _MASK32,
            ((p0 >> 32) & _MASK32) ^ d ^ k1,
            p0 & _MASK32,
        )
        k0 = (k0 + 0x9E3779B9) & _MASK32
        k1 = (k1 + 0xBB67AE85) & _MASK32
    bits = torch.stack((a, b, c, d), dim=1).flatten()[:n]
    return (bits >> 8).float() * (2.0**-24)


@dataclass(frozen=True)
class RoundingDraws:
    """One cast's Philox key, starting block and logical size."""

    _state: torch.Tensor
    num_values: int
    num_blocks: int

    @property
    def seed(self) -> Tensor:
        return self._state[0]

    @property
    def block_offset(self) -> Tensor:
        return self._state[1]

    def device_state(self, num_values: int, device: torch.device) -> Tensor:
        """Return the key/counter pair for a CUDA kernel consuming this key."""
        if self._state.device != device or not self._state.is_cuda:
            raise ValueError("rounding key must be on the input CUDA device")
        if num_values != self.num_values:
            raise ValueError("rounding key must cover exactly the input elements")
        self._state.record_stream(torch.cuda.current_stream(device))
        return self._state

    def uniform(self, shape: Iterable[SupportsIndex] | None = None) -> Tensor:
        """Return the FP32 samples for this cast in logical element order."""
        if self.num_values > 4 * self.num_blocks:
            raise ValueError("FP32 uniform samples require one word per value")
        shape = (self.num_values,) if shape is None else tuple(map(index, shape))
        if any(d < 0 for d in shape) or prod(shape) != self.num_values:
            raise ValueError("shape must match the number of draws")
        if not self._state.is_cuda:
            return _cpu_uniform(*self._state.tolist(), self.num_values).view(shape)
        if triton is None:
            raise RuntimeError("CUDA rounding requires Triton")
        out = torch.empty(shape, device=self._state.device, dtype=torch.float32)
        if self.num_values:
            with torch.cuda.device(self._state.device):
                _uniform[(triton.cdiv(self.num_values, 4 * 256),)](
                    self._state, out, self.num_values, BLOCK=256
                )
            self._state.record_stream(torch.cuda.current_stream(self._state.device))
        return out


class RoundingKey:
    """Philox input for one microbatch or one standalone kernel.

    Named sites share the input address, so captured graphs read the new seed
    on every replay. Neither draws() nor packed() modifies that input.
    """

    def __init__(
        self, seed: int, device: torch.device | str | int = "cpu", *, rank: int = 0
    ) -> None:
        self._input = torch.tensor(
            [_unsigned64(seed, "seed"), _unsigned64(rank << 48, "rank offset")],
            dtype=torch.uint64,
            device=device,
        )
        self._parent: RoundingKey | None = None
        self._name = ""
        self._site = 0

    @property
    def device(self) -> torch.device:
        return (self._parent or self)._input.device

    def to(self, device: torch.device | str) -> Self:
        """Move the shared graph input when a model is moved before capture."""
        root = self._parent or self
        if root.device.type == "meta":
            root._input = torch.zeros_like(root._input, device=device)
        else:
            root._input = root._input.to(device)
        return self

    def site(self, name: str) -> RoundingKey:
        """Derive an operation key independent of Python's process-specific hash."""
        child = copy(self)
        child._parent = self._parent or self
        child._name = f"{self._name}/{name}"
        digest = blake2b(child._name.encode(), digest_size=8).digest()
        child._site = int.from_bytes(digest, signed=True)
        return child

    def draws(
        self, n: int, stream: RoundingStream = RoundingStream.STANDALONE
    ) -> RoundingDraws:
        """One 32-bit word per element."""
        return self._draws(n, 4, stream)

    def packed(
        self, n: int, stream: RoundingStream = RoundingStream.STANDALONE
    ) -> RoundingDraws:
        """One 32-bit word per four elements for packed FP8 conversions."""
        return self._draws(n, 16, stream)

    def _draws(
        self, n: int, values_per_block: int, stream: RoundingStream
    ) -> RoundingDraws:
        if not 0 <= n <= values_per_block * (1 << _BLOCK_BITS):
            raise ValueError("draw count exceeds the Philox stream range")
        source = (self._parent or self)._input
        offset = stream << _BLOCK_BITS
        if not (self._site or offset):
            words = source
        elif source.is_cuda:
            if triton is None:
                raise RuntimeError("CUDA rounding requires Triton")
            words = torch.empty_like(source)
            with torch.cuda.device(source.device):
                _derive[(1,)](source, words, self._site, offset, num_warps=1)
            source.record_stream(torch.cuda.current_stream(source.device))
        else:
            words = source.clone()
            words.view(torch.int64)[0].bitwise_xor_(self._site)
            words.view(torch.int64)[1].bitwise_or_(offset)
        return RoundingDraws(words, n, (n + values_per_block - 1) // values_per_block)


def model_rounding_key(model: nn.Module) -> RoundingKey:
    """Share a non-persistent CUDA graph input across all of a model's casts."""
    key = getattr(model, "_sr_key", None)
    if key is None:
        key = RoundingKey(0, next(model.parameters()).device)
        setattr(model, "_sr_key", key)
    return key


def bind_rounding_seed(model: nn.Module, seed: int | None, rank: int) -> None:
    """Stage the current microbatch's input without consulting any previous batch."""
    key = getattr(model, "_sr_key", None)
    if key is None:
        return
    source = RoundingKey(randbits(64) if seed is None else seed, rank=rank)
    key._input.copy_(source._input, non_blocking=True)
    if (shared := getattr(model, "_sr_replicas", None)) is not None:
        # HSDP rounds a shard that has already been averaged across replicas.
        group, reduced = shared
        reduced._input.copy_(key._input)
        torch.distributed.broadcast(
            reduced._input.view(torch.int64), group=group, group_src=0
        )
