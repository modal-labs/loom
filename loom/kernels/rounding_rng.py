"""Replayable Philox4x32-10 reservations for stochastic rounding.

Each counter block supplies four 32-bit words. A uniform sample uses the
high 24 bits of one word. A packed FP8 conversion rounds four values per word.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from operator import index
from threading import Lock
from typing import Self, SupportsIndex

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1


if triton is not None:

    @triton.jit
    def _document_states(
        State: tl.tensor,
        Keys: tl.tensor,
        Out: tl.tensor,
        layer: tl.tensor,
        count: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        key = tl.load(Keys + i, i < count, 0).to(tl.uint64)
        # Ordinary reservations use zero for the upper two counter words.
        lo, hi, _, _ = tl.philox(
            tl.load(State),
            key.to(tl.uint32),
            (key >> 32).to(tl.uint32),
            tl.full((BLOCK,), layer, tl.uint32),
            tl.full((BLOCK,), 1, tl.uint32),
        )
        tl.store(Out + i, lo.to(tl.uint64) | (hi.to(tl.uint64) << 32), i < count)

    @triton.jit
    def _route_states(
        Keys: tl.tensor,
        Out: tl.tensor,
        count: tl.tensor,
        site: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        seed = tl.load(Keys + 2 * i, i < count, 0)
        route = tl.load(Keys + 2 * i + 1, i < count, 0).to(tl.uint64)
        # The high two bits separate down, gate and both weight streams.
        first = (site << 62) | ((route & ((1 << 42) - 1)) << 20)
        tl.store(Out + 2 * i, seed, i < count)
        tl.store(Out + 2 * i + 1, first, i < count)

    @triton.jit
    def _reserve(
        State: tl.tensor, Reservation: tl.tensor, blocks: tl.tensor, Rows: tl.tensor
    ) -> None:
        # One atomic transaction gives every caller a disjoint range, including
        # when independent graphs and streams reserve on the same generator.
        count = tl.cast(blocks, tl.uint64)
        if Rows is not None:
            count *= tl.load(Rows).to(tl.uint64)
        start = tl.atomic_add(State + 1, count, sem="relaxed")
        tl.store(Reservation, tl.load(State))
        tl.store(Reservation + 1, start)

    @triton.jit
    def _uniform(
        Reservation: tl.tensor, Out: tl.tensor, n: tl.tensor, BLOCK: tl.constexpr
    ) -> None:
        block = tl.program_id(0).to(tl.uint64) * BLOCK + tl.arange(0, BLOCK)
        seed = tl.load(Reservation)
        counter = tl.load(Reservation + 1) + block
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


def _cpu_philox(
    seed: int, block: Tensor, c: Tensor, d: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # torch.int64 multiplication retains the low 64 product bits. Masking the
    # arithmetic right shift below extracts the high half of a 32x32 product.
    a, b = block & _MASK32, (block >> 32) & _MASK32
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
    return a, b, c, d


def _cpu_uniform(seed: int, offset: int, n: int) -> Tensor:
    signed_offset = offset if offset < (1 << 63) else offset - (1 << 64)
    block = torch.arange((n + 3) // 4, dtype=torch.int64, device="cpu") + signed_offset
    zero = torch.zeros_like(block)
    bits = torch.stack(_cpu_philox(seed, block, zero, zero), dim=1).flatten()[:n]
    return (bits >> 8).float() * (2.0**-24)


@dataclass(frozen=True)
class RoundingReservation:
    """The seed and starting Philox block of one logical group of draws.

    Reuse this object during recomputation. A CUDA graph rewrites its captured
    reservation on replay. Call snapshot() before the next replay to retain a
    particular launch's reservation beyond that point. Order cross-stream
    consumers after the stream that produced the reservation.
    """

    _state: torch.Tensor
    num_values: int
    num_blocks: int

    @property
    def seed(self) -> Tensor:
        return self._state[..., 0]

    @property
    def block_offset(self) -> Tensor:
        return self._state[..., 1]

    def device_state(self, num_values: int, device: torch.device) -> Tensor:
        """Return the key/counter pair for a CUDA kernel consuming this reservation."""
        if self._state.device != device or not self._state.is_cuda:
            raise ValueError("rounding reservation must be on the input CUDA device")
        if num_values != self.num_values:
            raise ValueError(
                "rounding reservation must cover exactly the input elements"
            )
        self._state.record_stream(torch.cuda.current_stream(device))
        return self._state

    def snapshot(self) -> RoundingReservation:
        return RoundingReservation(
            self._state.clone(), self.num_values, self.num_blocks
        )

    def uniform(self, shape: Iterable[SupportsIndex] | None = None) -> Tensor:
        """Recreate these FP32 random samples without advancing the generator."""
        if self._state.ndim != 1 or self.num_values > 4 * self.num_blocks:
            raise ValueError("FP32 uniform samples require one reserved word per value")
        shape = (self.num_values,) if shape is None else tuple(map(index, shape))
        if any(d < 0 for d in shape) or prod(shape) != self.num_values:
            raise ValueError(
                "requested shape must contain exactly the reserved number of values"
            )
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


class SeedGenerator:
    """An independent 64-bit Philox key and a 64-bit block counter on CPU or CUDA.

    reserve() advances by ceil(n/4) for full-word draws. reserve_rounding()
    advances by ceil(n/16) for packed FP8 rounding. Both count modulo 2**64.
    The same seed and ordered requests reproduce the same reservations.
    Concurrent unordered streams get disjoint blocks. Their issue order at the
    atomic instruction determines the assignment. Separate generators or explicit
    stream dependencies give deterministic per-consumer assignment. Draws repeat
    after exhausting all 2**64 blocks under one seed.

    CUDA replay executes the reservation on the device each time. Keep this
    generator alive while its CUDA graph is in use. Checkpoint save/load are
    quiescent operations: they synchronize pending GPU work and preserve the
    address used by already captured graphs.
    """

    def __init__(
        self, seed: SupportsIndex, device: torch.device | str | int = "cpu"
    ) -> None:
        seed = _unsigned64(seed, "seed")
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("rounding RNG supports CPU and CUDA")
        if device.type == "cuda" and triton is None:
            raise RuntimeError("CUDA rounding reservations require Triton")
        self._state = torch.tensor([seed, 0], dtype=torch.uint64, device=device)
        self._lock = Lock()

    @property
    def device(self) -> torch.device:
        return self._state.device

    def for_documents(
        self, keys: Tensor, layer_index: int
    ) -> tuple[SeedGenerator, ...]:
        """Derive fresh cursors from the root seed, document ID and logical layer.

        Neither pack position nor the root cursor enters the Philox counter.
        Recomputing a layer regenerates exactly the same initial cursors.
        """
        seeds = self.document_seeds(keys, layer_index)
        states = torch.stack((seeds, torch.zeros_like(seeds)), 1).view(torch.uint64)
        return tuple(self._from_state(state) for state in states.unbind())

    def seed_tensor(self) -> Tensor:
        """Snapshot all 64 seed bits in the document keys' wire dtype."""
        return self._state.view(torch.int64)[0].clone()

    def document_seeds(
        self, keys: Tensor, layer_index: int, *, seed: Tensor | None = None
    ) -> Tensor:
        """Derive one seed per source row before experts are placed on peers."""
        if seed is None:
            seed = self._state.view(torch.int64)[0]
        if (
            keys.device != self.device
            or keys.dtype != torch.int64
            or keys.ndim != 1
            or not keys.is_contiguous()
            or seed.device != self.device
            or seed.dtype != torch.int64
            or seed.numel() != 1
            or not 0 <= layer_index <= _MASK32
        ):
            raise ValueError(
                "expected contiguous int64 document keys and a uint32 layer"
            )
        n = keys.numel()
        if not n:
            return torch.empty_like(keys)
        if keys.is_cuda:
            assert triton is not None
            seeds = torch.empty_like(keys)
            with torch.cuda.device(self.device):
                _document_states[(triton.cdiv(n, 128),)](
                    seed, keys, seeds, layer_index, n, BLOCK=128
                )
            return seeds
        else:
            lo, hi, _, _ = _cpu_philox(
                int(seed.item()) & _MASK64,
                keys,
                torch.full_like(keys, layer_index),
                torch.ones_like(keys),
            )
            return lo | (hi << 32)

    def for_routes(
        self, route_keys: Tensor, *, max_runs_per_expert: int | None = None
    ) -> RoutedRounding:
        """Bind a single MoE call's routed rows, filled after peer placement."""
        return RoutedRounding(self, route_keys, max_runs_per_expert)

    @classmethod
    def _from_state(cls, state: Tensor) -> Self:
        gen = cls.__new__(cls)
        gen._state = state
        gen._lock = Lock()
        return gen

    def to(self, device: torch.device | str) -> Self:
        """Move the cursor between devices at a quiescent model boundary."""
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("rounding RNG supports CPU and CUDA")
        if device.type == "cuda" and triton is None:
            raise RuntimeError("CUDA rounding reservations require Triton")
        with self._lock:
            if self.device != device:
                if self._state.is_cuda:
                    torch.cuda.synchronize(self.device)
                self._state = self._state.to(device)
        return self

    def reserve(self, num_values: SupportsIndex) -> RoundingReservation:
        """Reserve one full 32-bit Philox word for each value."""
        return self._reserve_blocks(num_values, 4)

    def reserve_rounding(self, num_values: SupportsIndex) -> RoundingReservation:
        """Reserve one 32-bit random operand per four FP8 values."""
        return self._reserve_blocks(num_values, 16)

    def reserve_rounding_prefix(
        self, num_values: int, capacity: int, live_rows: Tensor
    ) -> RoundingReservation:
        """Advance only for the live prefix of a fixed-size FP8 cast.

        The reservation describes the physical kernel input. Consumers must
        discard padded outputs, whose counters can overlap the next cast.
        Each row must consume an integral number of Philox blocks.
        """
        if (
            capacity <= 0
            or num_values % (16 * capacity)
            or live_rows.ndim != 0
            or live_rows.dtype not in (torch.int32, torch.int64)
            or live_rows.device != self.device
        ):
            raise ValueError(
                "expected a device integer scalar and rows of complete Philox blocks"
            )
        torch._assert_async(
            (live_rows >= 0) & (live_rows <= capacity), "live prefix outside capacity"
        )
        return self._reserve_blocks(num_values, 16, capacity, live_rows)

    def _reserve_blocks(
        self,
        num_values: SupportsIndex,
        values_per_block: int,
        capacity: int = 1,
        live_rows: Tensor | None = None,
    ) -> RoundingReservation:
        num_values = index(num_values)
        if not 0 <= num_values <= values_per_block * _MASK64:
            raise ValueError("request must fit in unsigned 64-bit Philox block units")
        blocks = (num_values + values_per_block - 1) // values_per_block
        with self._lock:
            if not self._state.is_cuda:
                token = self._state.clone()
                advance = blocks
                if live_rows is not None:
                    advance = int(live_rows.item()) * (blocks // capacity)
                next_block = (int(token[1].item()) + advance) & _MASK64
                self._state[1].copy_(
                    torch.tensor(next_block, dtype=torch.uint64, device="cpu")
                )
            else:
                token = torch.empty_like(self._state)
                with torch.cuda.device(self.device):
                    _reserve[(1,)](
                        self._state, token, blocks // capacity, live_rows, num_warps=1
                    )
                self._state.record_stream(torch.cuda.current_stream(self.device))
        return RoundingReservation(token, num_values, blocks)

    def state_dict(self) -> dict[str, int]:
        with self._lock:
            if self._state.is_cuda:
                torch.cuda.synchronize(self.device)
            seed, block_offset = self._state.tolist()
        return {"seed": seed, "block_offset": block_offset}

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        values = [_unsigned64(state[name], name) for name in ("seed", "block_offset")]
        with self._lock:
            if self._state.is_cuda:
                torch.cuda.synchronize(self.device)
            self._state.copy_(torch.tensor(values, dtype=torch.uint64, device="cpu"))


class RoutedRounding(SeedGenerator):
    """Philox blocks indexed by logical route, independent of expert placement.

    The two columns hold the source document's layer seed and
    (global expert << 42) | (document-local token * topk + choice).
    Each projection owns a fixed counter range. CUDA graphs reread the
    route table on every replay, without consuming the model's RNG cursor.
    """

    def __init__(
        self, root: SeedGenerator, route_keys: Tensor, max_runs_per_expert: int | None
    ) -> None:
        if (
            route_keys.device != root.device
            or route_keys.dtype != torch.int64
            or route_keys.ndim != 2
            or route_keys.size(1) != 2
            or not route_keys.is_contiguous()
        ):
            raise ValueError("expected a contiguous [routes, 2] int64 key table")
        if max_runs_per_expert is not None and max_runs_per_expert <= 0:
            raise ValueError("max_runs_per_expert must be positive")
        self._state = root._state
        self._lock = root._lock
        self.route_keys = route_keys
        self.max_runs_per_expert = max_runs_per_expert or route_keys.size(0)
        self._site = 0

    @property
    def gate(self) -> bool:
        """The first backward projection is down and the second is gate/up."""
        return self._site == 1

    def reserve_rounding_prefix(
        self, num_values: int, capacity: int, live_rows: Tensor
    ) -> RoundingReservation:
        # Graph padding and EP alignment can change the physical row count.
        # The metadata already identifies every live row independently.
        return self.reserve_rounding(num_values)

    def _reserve_blocks(
        self,
        num_values: SupportsIndex,
        values_per_block: int,
        capacity: int = 1,
        live_rows: Tensor | None = None,
    ) -> RoundingReservation:
        values = index(num_values)
        rows = self.route_keys.size(0)
        if (
            self._site > 1
            or values_per_block != 16
            or values < 0
            or values % (16 * max(1, rows))
            or values > rows * (16 << 20)
        ):
            raise ValueError(
                "expected down and gate gradients with complete FP8 blocks"
            )
        state = torch.empty_like(self.route_keys, dtype=torch.uint64)
        if rows and self.route_keys.is_cuda:
            assert triton is not None
            with torch.cuda.device(self.device):
                _route_states[(triton.cdiv(rows, 128),)](
                    self.route_keys, state, rows, self._site, BLOCK=128
                )
                self.route_keys.record_stream(torch.cuda.current_stream(self.device))
        elif rows:
            state[:, 0].copy_(self.route_keys[:, 0])
            routes = self.route_keys[:, 1] & ((1 << 42) - 1)
            state[:, 1].copy_((self._site << 62) | (routes << 20))
        self._site += 1
        return RoundingReservation(state, values, values // 16)
