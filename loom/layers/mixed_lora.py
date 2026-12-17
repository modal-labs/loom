"""Grouped LoRA projections for per-expert factors and mixed adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.moe.grouped_linear import grouped_linear
from ..numerics import DType

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..kernels.moe.peer_pipeline import GateWaves


def per_expert_lora(lora: tuple[Tensor, ...] | None) -> bool:
    """Gate B always has an expert axis. Gate A has one only without sharing."""
    return lora is not None and lora[0].ndim == lora[1].ndim


def validate_lora(
    states: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    lora: tuple[Tensor, ...] | None,
    adapter_slots: Tensor | None,
) -> None:
    """Check the expert and optional adapter axes before dispatch."""
    if adapter_slots is not None and (
        states.ndim != 2
        or adapter_slots.shape != (states.size(0),)
        or adapter_slots.dtype not in (torch.int32, torch.int64)
        or adapter_slots.device != states.device
    ):
        raise ValueError(
            "adapter_slots must be one integer per source token on the states device"
        )
    if lora is None or len(lora) != 6 or lora[0].ndim < 2:
        raise ValueError("expected six LoRA factors per adapter")
    if adapter_slots is None and lora[1].ndim == 4:
        raise ValueError("stacked LoRA factors require one adapter slot per token")
    rank, hidden = lora[0].shape[-2:]
    adapters = lora[0].size(0) if adapter_slots is not None else 1
    prefix = (adapters,) if adapter_slots is not None else ()
    experts, width, base_hidden = gate_up.shape
    inner = width // 2
    outer = (experts,) if per_expert_lora(lora) else ()
    shapes = (
        (*outer, rank, hidden),
        (experts, inner, rank),
        (*outer, rank, hidden),
        (experts, inner, rank),
        (experts, rank, inner),
        (*outer, hidden, rank),
    )
    if (
        min(adapters, rank) < 1
        or width % 2
        or states.ndim != 2
        or base_hidden != hidden
        or states.size(1) != hidden
        or down.shape != (experts, hidden, inner)
        or any(
            w.shape != prefix + shape
            or w.device != states.device
            or not w.is_floating_point()
            for w, shape in zip(lora, shapes, strict=True)
        )
    ):
        raise ValueError(
            "LoRA factors must match the adapter, expert, hidden and rank dimensions"
        )
    if adapter_slots is None:
        return
    valid = ((adapter_slots >= 0) & (adapter_slots < adapters)).all() & (
        adapter_slots[1:] >= adapter_slots[:-1]
    ).all()
    message = "source adapter slots must be sorted and inside the stacked LoRA bank"
    if states.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def project_by_adapter(rows: Tensor, weights: Tensor, slots: Tensor) -> Tensor:
    """Project contiguous source spans directly with their adapter's weight."""
    if not rows.size(0):
        return F.linear(rows, weights[0].to(rows.dtype))
    ends = torch.searchsorted(
        slots,
        torch.arange(1, weights.size(0) + 1, device=slots.device, dtype=slots.dtype),
    ).int()
    return grouped_linear(rows, weights, ends, use_cute=True)


def mixed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertBank,
    down: ExpertBank,
    *,
    lora: tuple[Tensor, ...],
    shared_reduced: Tensor | None,
    backend: str,
    activation: str,
    adapter_ends: Tensor | None = None,
    save_preactivation: DType | None = None,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    gate_waves: GateWaves | None = None,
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

    if not rows.size(0):
        # Preserve every backward edge for empty inputs.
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

    def project(x: Tensor, bank: ExpertBank, waves: GateWaves | None = None) -> Tensor:
        if is_native_weight(bank):
            return bank.project(x, cu, waves=waves)
        if backend == "cute":
            return _ExpertProjection.apply(x, bank, cu, config, waves)
        return _reference_projection(x, bank, ends)

    gate_a, gate_b, up_a, up_b, down_a, down_b = lora
    pre = project(rows, gate_up, gate_waves)
    if gate_up_bias is not None or down_bias is not None:
        experts = torch.searchsorted(
            ends,
            torch.arange(rows.size(0), device=ends.device, dtype=ends.dtype),
            right=True,
        )
    if gate_up_bias is not None:
        pre = pre + gate_up_bias.index_select(0, experts).to(pre.dtype)
    offsets = adapter_ends if adapter_ends is not None else ends

    def expert_major(factors: Tensor) -> Tensor:
        if adapter_ends is None:
            return factors
        return factors.transpose(0, 1).flatten(0, 1)

    def expert_adapter(x: Tensor, factors: Tensor) -> Tensor:
        return grouped_linear(x, expert_major(factors), offsets, use_cute=True)

    if shared_reduced is None:
        # Each route now knows both its expert and adapter. Project only
        # assigned rows, keeping the same ordering as the wide GEMMs.
        reduced = expert_adapter(rows, torch.cat((gate_a, up_a), dim=-2))
        gate_r, up_r = reduced.chunk(2, -1)
    else:
        gate_r, up_r = shared_reduced.chunk(2, -1)
        # Replicate only the small shared weights, keeping activations sorted.
        down_b = down_b.unsqueeze(1).expand(-1, ends.numel(), -1, -1)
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
            down_a=expert_major(down_a),
            ends=offsets,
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
        z = expert_adapter(act, down_a)
    return y + expert_adapter(z, down_b)
