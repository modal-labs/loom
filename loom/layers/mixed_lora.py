"""Grouped LoRA projections for batches containing multiple adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.moe.grouped_linear import (
    DocumentFactors,
    document_linear,
    grouped_linear,
)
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
    if states.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def project_by_adapter(
    rows: Tensor,
    weights: Tensor,
    slots: Tensor,
    documents: DocumentFactors | None = None,
) -> Tensor:
    """Project contiguous source spans directly with their adapter's weight."""
    if not rows.size(0):
        y = F.linear(rows, weights[0].to(rows.dtype))
        if documents is not None:
            for edge in (documents.edges[0], documents.edges[2]):
                y = y + edge[:0].sum().to(rows.dtype)
        return y
    groups = documents.slots.numel() if documents is not None else weights.size(0)
    ends = torch.searchsorted(
        slots,
        torch.arange(1, groups + 1, device=slots.device, dtype=slots.dtype),
    ).int()
    if documents is not None:
        return document_linear(
            rows,
            weights,
            documents.offsets(ends, weights.size(0)),
            documents,
            0,
            F.pad(ends, (1, 0)),
        )
    return grouped_linear(rows, weights, ends, use_cute=True)


def mixed_mlp(
    rows: Tensor,
    ends: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    lora: tuple[Tensor, ...],
    adapter_ends: Tensor,
    documents: DocumentFactors | None = None,
    shared_reduced: Tensor,
    backend: str,
    activation: str,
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
        factors = lora if documents is None else documents.edges
        for operand in (
            shared_reduced,
            gate_up,
            down,
            gate_up_bias,
            down_bias,
            *factors,
        ):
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
    gate_r, up_r = shared_reduced.chunk(2, -1)

    if documents is not None:
        lora_cu = documents.offsets(adapter_ends, gate_b.size(0))
        document_cu = F.pad(adapter_ends, (1, 0))
    else:
        lora_cu, document_cu = None, None

    def project_factor(x: Tensor, factors: Tensor, index: int) -> Tensor:
        if documents is not None:
            assert lora_cu is not None
            return document_linear(x, factors, lora_cu, documents, index, document_cu)
        return grouped_linear(x, factors, adapter_ends, use_cute=True)

    def expert_adapter(x: Tensor, factors: Tensor, index: int) -> Tensor:
        return project_factor(x, factors.transpose(0, 1).flatten(0, 1), index)

    dg, du = expert_adapter(gate_r, gate_b, 1), expert_adapter(up_r, up_b, 3)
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
            ends=lora_cu[1:] if lora_cu is not None else adapter_ends,
            documents=documents,
            document_cu=document_cu,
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
        z = expert_adapter(act, down_a, 4)
    # Keep large activations in expert order. Only the small shared factors
    # are repeated; autograd sums their gradients over all local experts.
    down_b = down_b.unsqueeze(0).expand(ends.numel(), *down_b.shape).flatten(0, 1)
    return y + project_factor(z, down_b, 5)
