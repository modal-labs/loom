"""Stateless Philox4x32-7 stochastic rounding.

A stream ID identifies a projection or parameter, rank and cast. Each kernel
XORs it with the microbatch seed and indexes the full counter by logical block.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from enum import IntEnum, unique
from functools import lru_cache
from hashlib import blake2b
from math import prod
from secrets import randbits

import torch
import torch.distributed as dist
from torch import Tensor, nn

PHILOX_ROUNDS = 7

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@unique
class RoundingStream(IntEnum):
    """Stable operation IDs (0 <= ID < 256) used to derive Philox streams."""

    ADJOINT_WEIGHT = 0x10  # Requantize transposed NVFP4 weights to MXFP8 for dX.
    EXPERT_DY = 0x11  # Cast expert projection output gradients to MXFP8.
    LINEAR_DY = 0x12  # Cast dense projection output gradients to MXFP8.
    GRAD_REDUCE_SCATTER = 0x20  # Pack gradients as MXFP8 for FSDP or ZeRO-1.
    GRAD_ACCUMULATION = 0x30  # Round the accumulated gradient to BF16 per microbatch.
    REPLICA_AVERAGE = 0x31  # Round ZeRO-1 replica averages to BF16.


if triton is not None:
    _ROUNDS = tl.constexpr(PHILOX_ROUNDS)

    @triton.jit
    def philox_words(key: tl.tuple, block: tl.tensor) -> tl.tensor:
        seed = tl.load(key[0]) ^ key[1].to(tl.uint64)
        a, b, c, d = tl.randint4x(seed, block.to(tl.uint64), n_rounds=_ROUNDS)
        # Interleave the counter's four words in logical element order.
        return tl.join(tl.join(a, c), tl.join(b, d))

    @triton.jit
    def pack_e4m3_sr(
        x0: tl.tensor,
        x1: tl.tensor,
        x2: tl.tensor,
        x3: tl.tensor,
        state: tl.tuple,
        block: tl.tensor,
    ) -> tl.tensor:
        # One Philox block supplies four packed FP8 conversions on Blackwell.
        words = philox_words(state, block).reshape(x0.shape)
        return tl.inline_asm_elementwise(
            "cvt.rs.satfinite.e4m3x4.f32 $0, {$4,$3,$2,$1}, $5;",
            constraints="=r,f,f,f,f,r",
            args=[x0, x1, x2, x3, words],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )


@lru_cache(maxsize=32768)
def _stream_ids(name: str, rank: int) -> dict[RoundingStream, int]:
    # Cache only immutable metadata. FSDP may rebuild a projection on each gather.
    return {
        op: int.from_bytes(
            blake2b(f"{rank}:{int(op)}:{name}".encode(), digest_size=8).digest(),
            signed=True,
        )
        for op in RoundingStream
    }


@dataclass(frozen=True)
class RoundingDraws:
    seed: Tensor
    stream_id: int

    def kernel_args(self, device: torch.device) -> tuple[Tensor, int]:
        if self.seed.device != device:
            raise ValueError("rounding draws must be on the input device")
        self.seed.record_stream(torch.cuda.current_stream(device))
        return self.seed, self.stream_id

    def uniform(self, shape: tuple[int, ...], *, offset: int = 0) -> Tensor:
        """CPU reference, one word per element starting at the logical offset."""
        if self.seed.device.type != "cpu":
            raise ValueError("expected CPU draws")
        n = prod(shape)
        seed = int(self.seed.item()) ^ self.stream_id
        mask = (1 << 32) - 1
        start, skip = divmod(offset, 4)
        stop = (offset + n + 3) // 4
        block = torch.arange(start, stop, dtype=torch.int64, device="cpu")
        a, b = block & mask, block >> 32
        c = d = torch.zeros_like(a)
        k0, k1 = seed & mask, (seed >> 32) & mask
        for _ in range(PHILOX_ROUNDS):
            p0, p1 = a * 0xD2511F53, c * 0xCD9E8D57
            a, b, c, d = (
                ((p1 >> 32) & mask) ^ b ^ k0,
                p1 & mask,
                ((p0 >> 32) & mask) ^ d ^ k1,
                p0 & mask,
            )
            k0 = (k0 + 0x9E3779B9) & mask
            k1 = (k1 + 0xBB67AE85) & mask
        bits = torch.stack((a, b, c, d), dim=1).flatten()[skip : skip + n]
        return ((bits >> 8).float() * 2.0**-24).view(shape)


def microstep_seed(run_seed: int, micro_step: int) -> int:
    """Derive a reproducible stochastic rounding seed from a microstep counter.

    This convention is optional. Callers can set `Microbatch.sr_seed` directly
    or leave it unset for a fresh random seed on each backward pass.
    """
    key = f"{run_seed}:{micro_step}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest())


def validate_sr_seed(seed: int | None) -> None:
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("sr_seed must be an unsigned 64-bit integer")


@dataclass
class _SeedInput:
    """Graph input shared by all sites, including hooks on autograd workers."""

    value: Tensor
    replicas: tuple[dist.ProcessGroup, RoundingKey] | None = None


class RoundingKey:
    """Named sites share one stable seed address for CUDA graph replay."""

    def __init__(
        self, seed: int, device: torch.device | str | int = "cpu", *, rank: int = 0
    ) -> None:
        validate_sr_seed(seed)
        self._input = _SeedInput(
            torch.tensor([seed], dtype=torch.uint64, device=device)
        )
        self._rank = rank
        self._name = ""
        self._ids = _stream_ids("", rank)

    @property
    def device(self) -> torch.device:
        return self._input.value.device

    def to(self, device: torch.device) -> None:
        seed = self._input.value
        self._input.value = (
            torch.zeros_like(seed, device=device)
            if self.device.type == "meta"
            else seed.to(device)
        )

    def seed_idle_ranks(
        self, group: dist.ProcessGroup, source: int, *, idle: bool
    ) -> None:
        """Give idle ZeRO-1 owners a current seed without changing active ranks."""
        seed = self._input.value.view(torch.int64)
        if not idle and group.rank() != source:
            seed = torch.empty_like(seed)
        dist.broadcast(seed, group=group, group_src=source)

    def share_replica_seed(self, group: dist.ProcessGroup) -> None:
        # A shard averaged over replicas must round identically on each one.
        key = RoundingKey(0, self.device, rank=dist.get_global_rank(group, 0))
        self._input.replicas = group, key

    @property
    def reduced(self) -> RoundingKey:
        return self._input.replicas[1] if self._input.replicas else self

    def site(self, name: str) -> RoundingKey:
        child = copy(self)
        child._name = f"{self._name}/{name}"
        child._ids = _stream_ids(child._name, self._rank)
        return child

    def draws(self, stream: RoundingStream) -> RoundingDraws:
        return RoundingDraws(self._input.value, self._ids[stream])


def model_rounding_key(model: nn.Module) -> RoundingKey:
    key = getattr(model, "_sr_key", None)
    rank = dist.get_rank() if dist.is_initialized() else 0
    if key is None or key._rank != rank:
        key = RoundingKey(0, next(model.parameters()).device, rank=rank)
        setattr(model, "_sr_key", key)
    return key


def bind_rounding_seed(model: nn.Module, seed: int | None) -> None:
    validate_sr_seed(seed)
    key = getattr(model, "_sr_key", None)
    if key is None:
        return
    value = key._input.value
    value.fill_(randbits(64) if seed is None else seed)
    if (shared := key._input.replicas) is not None:
        group, reduced = shared
        shared_seed = reduced._input.value.copy_(value)
        dist.broadcast(shared_seed.view(torch.int64), group=group, group_src=0)
