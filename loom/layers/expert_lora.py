"""Routed expert LoRA with hidden-side factors shared across experts."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .adapter_routing import ExpertBatch, current_adapter_routing, expert_batch
from .linear import active_factor, stack_factors


def _positive(scale: float) -> bool:
    return (
        type(scale) in (int, float)
        and isfinite(scale)
        and 0 < scale <= torch.finfo(torch.float32).max
    )


class ExpertLoRA(nn.Module):
    """One FP32 factor pair per projection. A maps in -> rank and B maps rank -> out.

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
        gated: bool = True,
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

        self.gated = gated
        if gated:
            self.gate_A = factor(rank, hidden)
        self.up_A = factor(rank, hidden)
        if gated:
            self.gate_B = factor(experts, intermediate, rank)
        self.up_B = factor(experts, intermediate, rank)
        self.down_A = factor(experts, rank, intermediate)
        self.down_B = factor(hidden, rank)
        self.reset_factors(scale=scales[0])

        if not rank:
            self.requires_grad_(False)
        self.extra_adapters = nn.ModuleList(
            ExpertLoRA(
                hidden,
                intermediate,
                experts,
                r,
                device,
                gated=gated,
                slot_scales=(s,),
            )
            for r, s in zip(ranks[1:], scales[1:], strict=True)
        )

    @property
    def lora_alpha(self) -> int:
        return self.rank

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
        bound = 1 / sqrt(self.up_A.size(-1))
        for name in self.RANDOM_FACTORS:
            if name == "gate_A" and not self.gated:
                continue
            axis = -2 if name.endswith("_A") else -1
            active_factor(getattr(self, name), self.rank, axis).uniform_(
                -bound, bound, generator=generator
            )
        if scale != 1:
            active_factor(self.down_B, self.rank, -1).mul_(scale)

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
