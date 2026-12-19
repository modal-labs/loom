"""Routed expert LoRA with hidden-side factors shared across experts."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .adapter_routing import ExpertBatch, current_adapter_routing, expert_batch


def _positive(scale: float) -> bool:
    return (
        type(scale) in (int, float)
        and isfinite(scale)
        and 0 < scale <= torch.finfo(torch.float32).max
    )


class ExpertLoRA(nn.Module):
    """Six ordinary FP32 factors. A maps in -> rank and B maps rank -> out.

    Shared hidden-side factors start random and per-expert factors start at
    zero. An expert's update stays zero until tokens are routed to it, yet its
    first gradients are already nonzero.
    """

    ZERO_FACTORS = ("gate_B", "up_B", "down_A")
    RANDOM_FACTORS = ("gate_A", "up_A", "down_B")

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        rank: int,
        device: torch.device | str,
        *,
        num_adapters: int = 1,
        slot_ranks: tuple[int, ...] | None = None,
        slot_scales: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if num_adapters < 1:
            raise ValueError("number of expert adapters must be positive")
        self.num_adapters = num_adapters
        ranks = (rank,) * num_adapters if slot_ranks is None else slot_ranks
        if len(ranks) != num_adapters or min(ranks) < 0:
            raise ValueError("Expected one nonnegative expert adapter rank per slot")
        scales = (1.0,) * num_adapters if slot_scales is None else slot_scales
        if len(scales) != num_adapters or not all(map(_positive, scales)):
            raise ValueError("Expected one positive expert adapter scale per slot")
        rank = ranks[0]
        self.rank = rank

        def factor(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, device=device, dtype=torch.float32))

        self.gate_A = factor(rank, hidden)
        self.up_A = factor(rank, hidden)
        self.gate_B = factor(experts, intermediate, rank)
        self.up_B = factor(experts, intermediate, rank)
        self.down_A = factor(experts, rank, intermediate)
        self.down_B = factor(hidden, rank)
        self.reset_factors(scale=scales[0])

        if not rank:
            self.requires_grad_(False)
        self.extra_adapters = nn.ModuleList(
            ExpertLoRA(hidden, intermediate, experts, r, device, slot_scales=(s,))
            for r, s in zip(ranks[1:], scales[1:], strict=True)
        )

    @property
    def lora_alpha(self) -> int:
        return self.rank

    def _factor(self, name: str) -> Tensor:
        """Narrow the rank axis while leaving the registered parameter at capacity."""
        weight: Tensor = getattr(self, name)
        axis = -2 if name.endswith("_A") else -1
        if self.rank == weight.size(axis):
            return weight
        # An empty slice in a mixed bank must not create a zero Adam gradient.
        if self.rank == 0:
            weight = weight.detach()
        return weight.narrow(axis, 0, self.rank)

    @torch.no_grad()
    def reset_factors(
        self, *, scale: float, generator: torch.Generator | None = None
    ) -> None:
        """Zero this slot, then draw its shared factors within 1 / sqrt(hidden).

        Like every B factor, down_B stores alpha / rank. Each factor stays zero
        beyond the logical rank.
        """
        if not _positive(scale):
            raise ValueError("Expected a positive expert adapter scale")
        for weight in self.parameters(recurse=False):
            weight.zero_()
        if not self.rank:
            return
        bound = 1 / sqrt(self.gate_A.size(-1))
        for name in self.RANDOM_FACTORS:
            self._factor(name).uniform_(-bound, bound, generator=generator)
        if scale != 1:
            self._factor("down_B").mul_(scale)

    def adapter_for_slot(self, slot: int) -> ExpertLoRA:
        if not 0 <= slot < self.num_adapters:
            raise ValueError("expert LoRA slot out of range")
        return self if slot == 0 else cast(ExpertLoRA, self.extra_adapters[slot - 1])

    def routed_factors(
        self, expert_ids: Tensor, group: dist.ProcessGroup | None
    ) -> tuple[tuple[Tensor, ...] | None, Tensor | None]:
        """Stack active parameters, keeping GPU slot IDs and rank capacity stable."""
        routing = current_adapter_routing() if self.num_adapters > 1 else None
        batch = expert_batch(group)
        if batch is None and group is not None and self.num_adapters > 1:
            batch = ExpertBatch.prepare(
                group, expert_ids, expert_ids.size(0), num_adapters=self.num_adapters
            )
        if batch is not None:
            active = batch.adapters
        else:
            active = tuple(slot for slot, _, _ in routing.spans) if routing else (0,)
        banks = [self.adapter_for_slot(slot) for slot in active]
        reserved = batch.reserved_rank if batch else 0
        rank = reserved or max((bank.rank for bank in banks), default=0)
        if not rank:
            return None, None
        names = ("gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B")
        if not reserved and len(banks) == 1:
            return tuple(banks[0]._factor(name) for name in names), None

        def stacked(name: str) -> Tensor:
            # Omit inactive leaves entirely so Adam receives None, not a zero
            # gradient. A shared zero placeholder occupies each unused slot.
            factors = []
            for bank in banks:
                tensor = bank._factor(name)
                if bank.rank < rank:
                    pad = (
                        (0, 0, 0, rank - bank.rank)
                        if name.endswith("_A")
                        else (0, rank - bank.rank)
                    )
                    tensor = F.pad(tensor, pad)
                factors.append(tensor)
            if reserved and len(active) < self.num_adapters:
                shape = list(getattr(self, name).shape)
                shape[-2 if name.endswith("_A") else -1] = rank
                full = [self.gate_A.new_zeros(shape)] * self.num_adapters
                for slot, value in zip(active, factors, strict=True):
                    full[slot] = value
                factors = full
            return (
                factors[0].unsqueeze(0) if len(factors) == 1 else torch.stack(factors)
            )

        slots = (
            routing.slots
            if routing is not None
            else expert_ids.new_zeros(expert_ids.size(0))
        )
        if not reserved:
            slots = torch.searchsorted(slots.new_tensor(active), slots)
        return tuple(stacked(name) for name in names), slots
