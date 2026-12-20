"""Routed expert LoRA with hidden-side factors shared across experts."""

from __future__ import annotations

from math import sqrt
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .adapter_routing import ExpertBatch, current_adapter_routing, expert_batch
from .linear import active_factor, stack_factors


class ExpertLoRA(nn.Module):
    """One FP32 factor pair per projection. A maps in -> rank and B maps rank -> out."""

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        rank: int,
        device: torch.device | str,
        *,
        gated: bool = True,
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
        rank = ranks[0]
        self.rank = rank

        def factor(*shape: int, zero: bool = False) -> nn.Parameter:
            allocate = torch.zeros if zero else torch.empty
            return nn.Parameter(allocate(shape, device=device, dtype=torch.float32))

        self.gated = gated
        if gated:
            self.gate_A = factor(rank, hidden)
            nn.init.uniform_(self.gate_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        self.up_A = factor(rank, hidden)
        if gated:
            self.gate_B = factor(experts, intermediate, rank, zero=True)
        self.up_B = factor(experts, intermediate, rank, zero=True)
        self.down_A = factor(experts, rank, intermediate)
        self.down_B = factor(hidden, rank, zero=True)
        nn.init.uniform_(self.up_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.down_A, -1 / sqrt(intermediate), 1 / sqrt(intermediate))

        if not rank:
            self.requires_grad_(False)
        self.extra_adapters = nn.ModuleList(
            ExpertLoRA(hidden, intermediate, experts, r, device, gated=gated)
            for r in ranks[1:]
        )

    @property
    def lora_alpha(self) -> int:
        return self.rank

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
        slots = None
        if reserved or len(banks) > 1:
            slots = routing.slots if routing else expert_ids.new_zeros(len(expert_ids))
            if not reserved:
                # Compact banks use only the adapters present across the EP group.
                slots = torch.searchsorted(slots.new_tensor(active), slots)

        def factor(name: str) -> Tensor:
            axis = -2 if name.endswith("_A") else -1
            if slots is None:
                return active_factor(getattr(banks[0], name), rank, axis)
            factors = [
                active_factor(getattr(bank, name), bank.rank, axis, rank)
                for bank in banks
            ]
            if reserved and len(active) < self.num_adapters:
                # Preserve graph slot IDs without attaching inactive leaves to autograd.
                shape = list(getattr(self, name).shape)
                shape[axis] = rank
                full = [self.up_A.new_zeros(shape)] * self.num_adapters
                for slot, value in zip(active, factors, strict=True):
                    full[slot] = value
                factors = full
            return stack_factors(factors)

        names = ("up_A", "up_B", "down_A", "down_B")
        if self.gated:
            names = ("gate_A", "gate_B", *names)
        return tuple(factor(name) for name in names), slots
