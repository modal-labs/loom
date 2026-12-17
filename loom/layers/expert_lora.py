"""Routed expert LoRA with hidden-side factors shared across experts."""

from __future__ import annotations

from collections.abc import Mapping
from math import sqrt
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .adapter_routing import ExpertBatch, current_adapter_routing, expert_batch

_FACTORS = ("gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B")


class ExpertLoRA(nn.Module):
    """Six ordinary FP32 factors. A maps in -> rank and B maps rank -> out."""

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
    ) -> None:
        super().__init__()
        if num_adapters < 1:
            raise ValueError("number of expert adapters must be positive")
        self.num_adapters = num_adapters
        ranks = (rank,) * num_adapters if slot_ranks is None else slot_ranks
        if len(ranks) != num_adapters or min(ranks) < 0:
            raise ValueError("Expected one nonnegative expert adapter rank per slot")
        self._rank_capacity = max(ranks)
        rank = ranks[0]
        self.rank = rank

        def factor(*shape: int, zero: bool = False) -> nn.Parameter:
            allocate = torch.zeros if zero else torch.empty
            return nn.Parameter(allocate(shape, device=device, dtype=torch.float32))

        self.gate_A = factor(rank, hidden)
        self.up_A = factor(rank, hidden)
        self.gate_B = factor(experts, intermediate, rank, zero=True)
        self.up_B = factor(experts, intermediate, rank, zero=True)
        self.down_A = factor(experts, rank, intermediate)
        self.down_B = factor(hidden, rank, zero=True)
        nn.init.uniform_(self.gate_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.up_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.down_A, -1 / sqrt(intermediate), 1 / sqrt(intermediate))

        if not rank:
            self.requires_grad_(False)
        self.extra_adapters = nn.ModuleList(
            ExpertLoRA(hidden, intermediate, experts, r, device) for r in ranks[1:]
        )

    @property
    def lora_alpha(self) -> int:
        return self.rank

    def _factor(
        self, name: str, weights: Mapping[Tensor, Tensor] | None = None
    ) -> Tensor:
        """Narrow the rank axis while leaving the registered parameter at capacity."""
        weight: Tensor = getattr(self, name)
        if weights is not None:
            weight = weights.get(weight, weight)
        axis = -2 if name.endswith("_A") else -1
        if self.rank == weight.size(axis):
            return weight
        # An empty slice in a mixed bank must not create a zero Adam gradient.
        if self.rank == 0:
            weight = weight.detach()
        return weight.narrow(axis, 0, self.rank)

    def adapter_for_slot(self, slot: int) -> ExpertLoRA:
        if not 0 <= slot < self.num_adapters:
            raise ValueError("expert LoRA slot out of range")
        return self if slot == 0 else cast(ExpertLoRA, self.extra_adapters[slot - 1])

    def document_factors(
        self, slot: int, weights: Mapping[Tensor, Tensor]
    ) -> tuple[Tensor, ...] | None:
        bank = self.adapter_for_slot(slot)
        if not bank.rank:
            return None
        return tuple(bank._factor(name, weights) for name in _FACTORS)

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
        if not reserved and group is None and self.num_adapters > 1:
            # Keep the gate/up split and the per-expert down-B reduction
            # unchanged even when only one local slot has tokens.
            rank = self._rank_capacity
        elif not reserved and len(banks) == 1:
            return tuple(banks[0]._factor(name) for name in _FACTORS), None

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
        return tuple(stacked(name) for name in _FACTORS), slots
