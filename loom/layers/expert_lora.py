"""Routed expert LoRA with hidden-side factors shared across experts."""

from __future__ import annotations

from contextlib import nullcontext
from math import sqrt
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from ..kernels.moe.grouped_linear import grouped_linear
from ..numerics import DType
from ..tracing import adapter_range
from .adapter_routing import ExpertBatch, current_adapter_routing, expert_batch

ExpertGroups = tuple[tuple[int, slice, Tensor, Tensor], ...]


class ExpertLoRA(nn.Module):
    """FP32 up/down factors with an optional gate for GLU experts.

    routed_factors serves both layouts. The eager gate/up methods and
    checkpointed_down are gated-only.
    """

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
        gated: bool = True,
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
        self.projections = ("gate", "up", "down") if gated else ("up", "down")
        self.compute_dtypes: dict[str, torch.dtype] = {}

        def factor(*shape: int, zero: bool = False) -> nn.Parameter:
            allocate = torch.zeros if zero else torch.empty
            return nn.Parameter(allocate(shape, device=device, dtype=torch.float32))

        if gated:
            self.gate_A = factor(rank, hidden)
        self.up_A = factor(rank, hidden)
        if gated:
            self.gate_B = factor(experts, intermediate, rank, zero=True)
        self.up_B = factor(experts, intermediate, rank, zero=True)
        self.down_A = factor(experts, rank, intermediate)
        self.down_B = factor(hidden, rank, zero=True)
        if gated:
            nn.init.uniform_(self.gate_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.up_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.down_A, -1 / sqrt(intermediate), 1 / sqrt(intermediate))

        if not rank:
            self.requires_grad_(False)
        self.extra_adapters = nn.ModuleList(
            ExpertLoRA(hidden, intermediate, experts, r, device, gated=gated)
            for r in ranks[1:]
        )

    @property
    def factor_names(self) -> tuple[str, ...]:
        return tuple(f"{p}_{f}" for p in self.projections for f in ("A", "B"))

    @property
    def expert_factor_names(self) -> tuple[str, ...]:
        """Factors with a leading expert axis. The others are shared."""
        *inputs, output = self.projections
        return (*(f"{p}_B" for p in inputs), f"{output}_A")

    def _require_gate(self) -> None:
        if "gate" not in self.projections:
            raise ValueError("the eager gate/up adapter API requires gated experts")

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

    def adapter_for_slot(self, slot: int) -> ExpertLoRA:
        if not 0 <= slot < self.num_adapters:
            raise ValueError("expert LoRA slot out of range")
        return self if slot == 0 else cast(ExpertLoRA, self.extra_adapters[slot - 1])

    def routed_factors(
        self, expert_ids: Tensor, group: dist.ProcessGroup | None
    ) -> tuple[tuple[Tensor, ...] | None, Tensor | None]:
        """Select active adapters and align heterogeneous ranks for grouped BF16 GEMMs."""
        routing = current_adapter_routing() if self.num_adapters > 1 else None
        active = [slot for slot, _, _ in routing.spans] if routing is not None else [0]
        slot_map = None
        if group is not None and self.num_adapters > 1:
            # Every executor needs the same adapter order, even if the local
            # input contains only a subset. Direct layer calls have no model context.
            batch = expert_batch(group) or ExpertBatch.prepare(
                group, expert_ids, expert_ids.size(0), num_adapters=self.num_adapters
            )
            active = list(batch.adapters)
            slot_map = batch.slot_map
        banks = [self.adapter_for_slot(slot) for slot in active]
        if any(
            dtype != torch.bfloat16
            for bank in banks
            for dtype in bank.compute_dtypes.values()
        ):
            raise ValueError("CuTe expert LoRA requires BF16 operand compute")
        rank = max(bank.rank for bank in banks)
        if rank == 0:
            return None, None
        names = self.factor_names
        if len(banks) == 1:
            return tuple(banks[0]._factor(name) for name in names), None

        def stacked(name: str) -> Tensor:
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
            return torch.stack(factors)

        source = (
            routing.slots
            if routing is not None
            else expert_ids.new_zeros(expert_ids.size(0))
        )
        slots = (
            slot_map.index_select(0, source)
            if slot_map is not None
            else torch.searchsorted(source.new_tensor(active), source)
        )
        return tuple(stacked(name) for name in names), slots

    def route_rows(
        self, token_ids: Tensor, ends: Tensor
    ) -> tuple[ExpertLoRA, ExpertGroups | None]:
        routing = current_adapter_routing() if self.num_adapters > 1 else None
        if routing is None:
            return self, None
        if len(routing.spans) == 1:
            return self.adapter_for_slot(routing.spans[0][0]), None
        return self, tuple(routing.expert_groups(token_ids, ends))

    def _shared_gate_up(self, states: Tensor) -> Tensor:
        self._require_gate()
        ga = self.compute_dtypes.get("gate_A", states.dtype)
        ua = self.compute_dtypes.get("up_A", states.dtype)
        gate_a, up_a = self._factor("gate_A"), self._factor("up_A")
        if ga == ua:
            outer = torch.cat((gate_a, up_a)).to(ga)
            return F.linear(states.to(ga), outer)
        gate = F.linear(states.to(ga), gate_a.to(ga))
        up = F.linear(states.to(ua), up_a.to(ua))
        return torch.cat((gate, up), dim=1)

    def source_gate_up(self, states: Tensor) -> Tensor:
        """Project each source token once, before its top-k copies go to expert owners."""
        self._require_gate()
        if self.num_adapters == 1 and self.rank and not self.compute_dtypes:
            return self._shared_gate_up(states)
        banks = [self.adapter_for_slot(i) for i in range(self.num_adapters)]
        rank = max(bank.rank for bank in banks)
        dtype = states.dtype
        # All ranks need the same wire width and type, including inactive adapter slots.
        for bank in banks:
            for name in ("gate_A", "up_A"):
                dtype = torch.promote_types(
                    dtype, bank.compute_dtypes.get(name, states.dtype)
                )
        routing = current_adapter_routing() if self.num_adapters > 1 else None
        spans = routing.spans if routing is not None else ((0, 0, len(states)),)
        parts = []
        for slot, start, stop in spans:
            bank = banks[slot]
            if not bank.rank:
                parts.append(states.new_zeros((stop - start, 2 * rank), dtype=dtype))
                continue
            with (
                torch.autocast(states.device.type, enabled=False)
                if bank.compute_dtypes
                else nullcontext()
            ):
                projected = bank._shared_gate_up(states[start:stop])
            if bank.rank < rank:
                projected = F.pad(
                    projected.unflatten(1, (2, bank.rank)), (0, rank - bank.rank)
                ).flatten(1)
            parts.append(projected.to(dtype))
        if not parts:
            return states.new_empty((0, 2 * rank), dtype=dtype)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def gate_up(
        self,
        states: Tensor,
        token_ids: Tensor,
        ends: Tensor,
        groups: ExpertGroups | None = None,
        source_lora: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if groups is None:
            return self._gate_up(states, token_ids, ends, source_lora)
        gates, ups, routed = [], [], []
        for slot, source, rows, offsets in groups:
            factors = self.adapter_for_slot(slot)
            local_tokens = token_ids.index_select(0, rows) - source.start
            gate, up = factors._gate_up(
                states[source],
                local_tokens,
                offsets,
                source_lora[source] if source_lora is not None else None,
            )
            gates.append(gate)
            ups.append(up)
            routed.append(rows)
        order = torch.cat(routed)
        gate, up = torch.cat(gates), torch.cat(ups)
        return torch.empty_like(gate).index_copy_(0, order, gate), torch.empty_like(
            up
        ).index_copy_(0, order, up)

    def _gate_up(
        self,
        states: Tensor,
        token_ids: Tensor,
        ends: Tensor,
        source_lora: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        self._require_gate()
        if not self.rank:
            zeros = states.new_zeros((token_ids.numel(), self.gate_B.size(1)))
            return zeros, zeros
        overrides = self.compute_dtypes
        with (
            adapter_range("expert_gate_up"),
            torch.autocast(states.device.type, enabled=False)
            if overrides
            else nullcontext(),
        ):
            projected = (
                self._shared_gate_up(states) if source_lora is None else source_lora
            )
            gate, up = projected.index_select(0, token_ids).chunk(2, dim=1)
            gate, up = gate[:, : self.rank], up[:, : self.rank]
            if overrides:
                gate = gate.to(overrides.get("gate_B", states.dtype))
                up = up.to(overrides.get("up_B", states.dtype))
            elif source_lora is not None:
                # Other adapter slots can widen the common transport dtype.
                dtype = (
                    torch.get_autocast_dtype(states.device.type)
                    if torch.is_autocast_enabled(states.device.type)
                    else states.dtype
                )
                gate, up = gate.to(dtype), up.to(dtype)
            gate = grouped_linear(gate, self._factor("gate_B"), ends)
            up = grouped_linear(up, self._factor("up_B"), ends)
            if overrides:
                return gate.to(states.dtype), up.to(states.dtype)
            return gate, up

    def down(
        self, activated: Tensor, ends: Tensor, groups: ExpertGroups | None = None
    ) -> Tensor:
        if groups is None:
            return self._down(activated, ends)
        parts = [
            self.adapter_for_slot(slot)._down(activated.index_select(0, rows), offsets)
            for slot, _, rows, offsets in groups
        ]
        combined = torch.cat(parts)
        return torch.empty_like(combined).index_copy_(
            0, torch.cat([rows for _, _, rows, _ in groups]), combined
        )

    def checkpointed_down(
        self,
        pre: Tensor,
        gate: Tensor,
        up: Tensor,
        ends: Tensor,
        groups: ExpertGroups | None,
        activation: str,
        dtype: DType,
    ) -> tuple[Tensor, Tensor]:
        """Save the combined gate/up and replay the input of each down-A factor."""
        from ..kernels.moe.recompute import checkpointed_activation

        self._require_gate()

        if groups is not None:
            parts = [
                self.adapter_for_slot(slot).checkpointed_down(
                    pre.index_select(0, rows),
                    gate.index_select(0, rows),
                    up.index_select(0, rows),
                    offsets,
                    None,
                    activation,
                    dtype,
                )
                for slot, _, rows, offsets in groups
            ]
            order = torch.cat([rows for _, _, rows, _ in groups])

            def restore(column: int) -> Tensor:
                values = torch.cat([part[column] for part in parts])
                return torch.empty_like(values).index_copy_(0, order, values)

            return restore(0), restore(1)

        # Explicit down-A compute overrides retain their original projection.
        project = (
            self.rank and self.compute_dtypes.get("down_A", pre.dtype) == pre.dtype
        )
        act, reduced = checkpointed_activation(
            pre,
            gate,
            up,
            activation,
            dtype,
            down_a=self._factor("down_A") if project else None,
            ends=ends,
        )
        return act, self._down(act, ends, reduced)

    def _down(
        self, activated: Tensor, ends: Tensor, reduced: Tensor | None = None
    ) -> Tensor:
        if not self.rank:
            return activated.new_zeros((len(activated), self.down_B.size(0)))
        overrides = self.compute_dtypes
        with (
            adapter_range("expert_down"),
            torch.autocast(activated.device.type, enabled=False)
            if overrides
            else nullcontext(),
        ):
            a_dtype = overrides.get("down_A", activated.dtype)
            b_dtype = overrides.get("down_B", activated.dtype)
            if reduced is None:
                reduced = grouped_linear(
                    activated.to(a_dtype), self._factor("down_A"), ends
                )
            if overrides:
                reduced = reduced.to(b_dtype)
            delta = F.linear(reduced, self._factor("down_B").to(b_dtype))
            return delta.to(activated.dtype) if overrides else delta
