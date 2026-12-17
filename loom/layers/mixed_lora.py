"""Grouped LoRA projections for batches containing multiple adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.moe.grouped_linear import grouped_linear
from ..numerics import DType

if TYPE_CHECKING:
    from ..kernels.moe.peer_pipeline import GateWaves
    from .moe import ExpertWeight


def validate_mixed_lora(
    states: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor,
    adapter_ranks: Tensor | None = None,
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
    if lora is None or len(lora) != 6 or lora[0].ndim != 3:
        raise ValueError(
            "adapter_slots requires six stacked adapter-major LoRA factors"
        )
    adapters, rank, hidden = lora[0].shape
    if adapter_ranks is not None and (
        adapter_ranks.shape != (adapters,)
        or adapter_ranks.dtype != torch.int32
        or adapter_ranks.device != states.device
        or not adapter_ranks.is_contiguous()
    ):
        raise ValueError("expected one device rank per LoRA slot")
    experts, width, base_hidden = gate_up.shape
    inner = width // 2
    shapes = (
        (adapters, rank, hidden),
        (adapters, experts, inner, rank),
        (adapters, rank, hidden),
        (adapters, experts, inner, rank),
        (adapters, experts, rank, inner),
        (adapters, hidden, rank),
    )
    if (
        min(adapters, rank) < 1
        or width % 2
        or base_hidden != hidden
        or states.size(1) != hidden
        or down.shape != (experts, hidden, inner)
        or any(
            w.shape != shape or w.device != states.device or not w.is_floating_point()
            for w, shape in zip(lora, shapes, strict=True)
        )
    ):
        raise ValueError(
            "stacked LoRA factors must match the adapter, expert, hidden and rank dimensions"
        )
    valid = ((adapter_slots >= 0) & (adapter_slots < adapters)).all() & (
        adapter_slots[1:] >= adapter_slots[:-1]
    ).all()
    message = "source adapter slots must be sorted and inside the stacked LoRA bank"
    if adapter_ranks is not None:
        valid = valid & ((adapter_ranks >= 0) & (adapter_ranks <= rank)).all()
        message += " and ranks must fit the reserved capacity"
    if states.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def project_by_adapter(
    rows: Tensor,
    gate: Tensor,
    up: Tensor,
    slots: Tensor,
    *,
    use_cute: bool = True,
    ranks: Tensor | None = None,
) -> Tensor:
    """Project contiguous source spans directly with their adapter's weight."""
    ends = torch.searchsorted(
        slots,
        torch.arange(1, gate.size(0) + 1, device=slots.device, dtype=slots.dtype),
    ).int()
    if ranks is not None:
        return torch.cat(
            [
                grouped_linear(rows, w, ends, ranks=ranks, expand=False)
                for w in (gate, up)
            ],
            dim=1,
        )
    weights = torch.cat((gate, up), dim=1)
    if not rows.size(0):
        return F.linear(rows, weights[0].to(rows.dtype))
    return grouped_linear(rows, weights, ends, use_cute=use_cute)


def mixed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    lora: tuple[Tensor, ...],
    adapter_ends: Tensor,
    adapter_ranks: Tensor | None = None,
    shared_reduced: Tensor,
    backend: str,
    activation: str,
    save_preactivation: DType | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    gate_waves: GateWaves | None = None,
    schedule: str = "base",
    projection_stream: torch.cuda.Stream | None = None,
    tile_m: int = 128,
    tile_n: int = 128,
    cluster_m: int = 1,
    cluster_n: int = 1,
) -> Tensor:
    """Wide projections use expert groups. LoRA uses (expert, adapter) subgroups."""
    from ..kernels.moe.torch_mlp import (
        _activation,
        _activation_cuda,
        _reference_projection,
        is_native_weight,
    )

    if schedule not in ("base", "adapter"):
        raise ValueError("unknown MoE kernel schedule")
    if not rows.size(0):
        # Preserve every backward edge, including both incoming all-to-alls.
        y = rows
        for operand in (shared_reduced, gate_up, down, gate_up_bias, down_bias, *lora):
            tensor = getattr(operand, "master", operand)
            if isinstance(tensor, Tensor) and tensor.requires_grad:
                y = y + tensor.narrow(0, 0, 0).sum().to(rows.dtype)
        return y

    cu = F.pad(ends, (1, 0))
    if backend == "cute":
        from ..kernels.moe.cute_mlp import _config, _ExpertProjection

        config = _config(rows.device, tile_m, tile_n, cluster_m, cluster_n)

    def project(
        x: Tensor, bank: ExpertWeight, waves: GateWaves | None = None
    ) -> Tensor:
        if is_native_weight(bank):
            return bank.project(x, cu, waves=waves)
        if backend == "cute":
            return _ExpertProjection.apply(x, bank, cu, config, waves)
        return _reference_projection(x, bank, ends)

    _, gate_b, _, up_b, down_a, down_b = lora
    pre = project(rows, gate_up, gate_waves)
    if gate_up_bias is not None or down_bias is not None:
        experts = torch.searchsorted(
            ends,
            torch.arange(rows.size(0), device=ends.device, dtype=ends.dtype),
            right=True,
        )
    if gate_up_bias is not None:
        pre = pre + gate_up_bias.index_select(0, experts).to(pre.dtype)
    if projection_stream is not None:
        torch.cuda.current_stream(rows.device).wait_stream(projection_stream)
    gate_r, up_r = shared_reduced.chunk(2, -1)

    def expert_adapter(x: Tensor, factors: Tensor, *, expand: bool = True) -> Tensor:
        return grouped_linear(
            x,
            factors.transpose(0, 1).flatten(0, 1),
            adapter_ends,
            ranks=adapter_ranks,
            expand=expand,
            use_cute=backend == "cute",
        )

    dg, du = expert_adapter(gate_r, gate_b), expert_adapter(up_r, up_b)
    z = None
    if save_preactivation is not None:
        from ..kernels.moe.recompute import checkpointed_activation

        act, z = checkpointed_activation(
            pre,
            dg,
            du,
            activation,
            save_preactivation,
            down_a=down_a.transpose(0, 1).flatten(0, 1),
            ends=adapter_ends,
            ranks=adapter_ranks,
            use_cute=backend == "cute",
        )
    elif backend == "cute":
        from ..kernels.moe.activation import gated_activation

        act = gated_activation(pre, dg, du, activation=activation)
    else:
        gate_fn = _activation_cuda if rows.is_cuda else _activation
        act = gate_fn(pre, dg, du, activation)
    y = project(act, down)
    if down_bias is not None:
        y = y + down_bias.index_select(0, experts).to(y.dtype)
    if z is None:
        z = expert_adapter(act, down_a, expand=False)
    if adapter_ranks is None:
        down_b = down_b.unsqueeze(0).expand(ends.numel(), *down_b.shape).flatten(0, 1)
    return y + grouped_linear(
        z, down_b, adapter_ends, use_cute=backend == "cute", ranks=adapter_ranks
    )
