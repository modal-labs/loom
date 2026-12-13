"""Useful model FLOPs for one forward/backward on real (unpadded) sequences.

Count two FLOPs per multiply-add. Each block processes S input rows. Both head
implementations receive credit for S-1 next-token predictions. Padding, unused
last-position logits, recompute, optimizer, communication, lookup and elementwise
work are excluded. Counts model full training and the active adapter graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass

from torch import nn

_flop_slot: ContextVar[int] = ContextVar("loom_flop_slot", default=0)


def current_flop_slot() -> int:
    """Return the active adapter index for the current model FLOP estimate."""
    return _flop_slot.get()


@dataclass
class FlopCount:
    forward: int = 0
    backward_activation: int = 0
    backward_weight: int = 0

    @property
    def backward(self) -> int:
        return self.backward_activation + self.backward_weight

    @property
    def total(self) -> int:
        return self.forward + self.backward


def estimate_model_flops(
    model: nn.Module,
    sequence_lengths: Sequence[int],
    *,
    adapter_slots: Sequence[int] | None = None,
) -> FlopCount | None:
    """Ask the provider for useful FLOPs. Supply each real sequence length once."""
    estimator = getattr(model, "estimate_flops", None)
    if estimator is None:
        return None
    lengths = tuple(sequence_lengths)
    if not lengths or any(type(s) is not int or s < 2 for s in lengths):
        raise ValueError("Expected real sequence lengths of at least two tokens")
    if adapter_slots is not None:
        grouped: dict[int, list[int]] = {}
        num_adapters = getattr(model, "num_adapters", 0)
        for slot, length in zip(adapter_slots, lengths, strict=True):
            if type(slot) is not int or not 0 <= slot < num_adapters:
                raise ValueError(
                    "FLOP accounting requires a valid adapter slot per document"
                )
            grouped.setdefault(slot, []).append(length)
        count = FlopCount()
        for slot, slot_lengths in grouped.items():
            token = _flop_slot.set(slot)
            try:
                part = estimator(slot_lengths)
            finally:
                _flop_slot.reset(token)
            count.forward += part.forward
            count.backward_weight += part.backward_weight
            count.backward_activation += part.backward_activation
    else:
        count = estimator(lengths)
    if not isinstance(count, FlopCount):
        raise TypeError("estimate_flops(sequence_lengths) must return a FlopCount")
    if any(
        type(n) is not int or n < 0
        for n in (count.forward, count.backward_activation, count.backward_weight)
    ):
        raise ValueError("FLOP counts must be nonnegative integers")
    return count
