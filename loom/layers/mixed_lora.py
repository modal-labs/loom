"""Grouped LoRA projections for batches containing multiple adapters."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.grouped_linear import grouped_linear, shared_adapter_linear
from ..kernels.moe.lora import expert_factors, grouped_deltas, validate_factors
from ..numerics import DType

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..kernels.moe.peer.pipeline import GateWaves


def validate_mixed_lora(
    states: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor,
    *,
    gated: bool,
) -> None:
    """Check the adapter-major banks and the source-token slot assignment."""
    if (
        states.ndim != 2
        or adapter_slots.shape != (states.size(0),)
        or adapter_slots.dtype not in (torch.int32, torch.int64)
        or adapter_slots.device != states.device
    ):
        raise ValueError(
            "adapter_slots must be one integer per source token on the states device"
        )
    if lora is None:
        raise ValueError("adapter_slots requires stacked adapter-major LoRA factors")
    experts, width, hidden = gate_up.shape
    inner = width // 2 if gated else width
    if (
        (gated and width % 2)
        or states.size(1) != hidden
        or down.shape != (experts, hidden, inner)
    ):
        raise ValueError("stacked LoRA factors require matching expert projections")
    validate_factors(lora, down.shape, states.device, gated=gated, stacked=True)
    adapters = lora[0].size(0)
    valid = ((adapter_slots >= 0) & (adapter_slots < adapters)).all() & (
        adapter_slots[1:] >= adapter_slots[:-1]
    ).all()
    message = "source adapter slots must be sorted and inside the stacked LoRA bank"
    if states.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def adapter_ends(slots: Tensor, adapters: int) -> Tensor:
    """Return the end of each adapter's span of sorted source tokens."""
    bounds = torch.arange(1, adapters + 1, device=slots.device, dtype=slots.dtype)
    return torch.searchsorted(slots, bounds).int()


def project_by_adapter(rows: Tensor, weights: Tensor, slots: Tensor) -> Tensor:
    """Project contiguous source spans directly with their adapter's weight."""
    if not rows.size(0):
        return F.linear(rows, weights[0].to(rows.dtype))
    ends = adapter_ends(slots, weights.size(0))
    return grouped_linear(rows, weights, ends, use_cute=True)


def mixed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    lora: tuple[Tensor, ...],
    adapter_ends: Tensor,
    shared_reduced: Tensor,
    backend: str,
    activation: str,
    save_preactivation: DType | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    gate_waves: GateWaves | None = None,
    combine: Callable[[Tensor], Tensor] | None = None,
    tile_m: int = 128,
    tile_n: int = 128,
    cluster_m: int = 1,
    cluster_n: int = 1,
) -> Tensor:
    """Wide projections use expert groups. LoRA uses (expert, adapter) subgroups."""
    from ..kernels.moe.torch_mlp import (
        _activation,
        _reference_projection,
        empty_expert_output,
        is_native_weight,
    )

    if not rows.size(0):
        return empty_expert_output(
            rows, shared_reduced, gate_up, down, gate_up_bias, down_bias, *lora
        )

    cu = F.pad(ends, (1, 0))
    if backend == "cute":
        from ..kernels.moe.cute_mlp import _config, _project_bank

        config = _config(rows.device, tile_m, tile_n, cluster_m, cluster_n)

    def project(x: Tensor, bank: ExpertBank, waves: GateWaves | None = None) -> Tensor:
        if backend == "cute":
            return _project_bank(x, bank, cu, config, waves)
        if is_native_weight(bank):
            return bank.project(x, cu, waves=waves)
        return _reference_projection(x, bank, ends)

    gate_b, up_b, down_a, down_b = expert_factors(lora, 0)
    pre = project(rows, gate_up, gate_waves)
    if gate_up_bias is not None or down_bias is not None:
        experts = torch.searchsorted(
            ends,
            torch.arange(rows.size(0), device=ends.device, dtype=ends.dtype),
            right=True,
        )
    if gate_up_bias is not None:
        pre = pre + gate_up_bias.index_select(0, experts).to(pre.dtype)

    def expert_major(factors: Tensor) -> Tensor:
        return factors.transpose(0, 1).flatten(0, 1)

    dg, du = grouped_deltas(
        shared_reduced,
        expert_major(gate_b) if gate_b is not None else None,
        expert_major(up_b),
        adapter_ends,
    )
    down_a = expert_major(down_a)
    if (
        activation == "clamped_relu2"
        or save_preactivation is not None
        or backend == "cute"
    ):
        from ..kernels.moe.recompute import expert_activation

        act, z = expert_activation(
            pre,
            activation,
            save_preactivation,
            deltas=(dg, du),
            down_a=down_a,
            ends=adapter_ends,
        )
    else:
        act = _activation(pre, dg, du, activation)
        z = None
    if z is None:
        z = grouped_linear(act, down_a, adapter_ends, use_cute=True)
    if combine is not None:
        # Captured layers share an adapter staging buffer. Replay needs the
        # original compact bank after the following layer overwrites it.
        down_b = down_b.clone()
    adapter_cu = F.pad(adapter_ends, (1, 0))

    def project_output(x: Tensor, bank: ExpertBank) -> Tensor:
        y = project(x, bank)
        if down_bias is not None:
            y = y + down_bias.index_select(0, experts).to(y.dtype)
        return y + shared_adapter_linear(z, down_b, adapter_cu)

    from ..kernels.moe.recompute import project_down

    return project_down(act, down, project_output, combine)
