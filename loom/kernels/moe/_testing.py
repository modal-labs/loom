"""Test-only expert parallelism reference independent of peer placement and transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import wait_tensor

from loom.layers.moe import MoEPlan, run_moe

from .routing.rows import CombineRows, DispatchRows, ExpertOutputNorm

if TYPE_CHECKING:
    from .cute_mlp import ExpertWeight
    from .weights.mxfp8_training import MXFP8GradKeys


def reference_moe(
    plan: MoEPlan,
    states: Tensor,
    expert_ids: Tensor,
    scores: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    *,
    group: dist.ProcessGroup,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
    output_norm: ExpertOutputNorm | None = None,
    lora: tuple[Tensor, ...] | None = None,
    adapter_slots: Tensor | None = None,
    mxfp8_grad_keys: MXFP8GradKeys | None = None,
) -> Tensor:
    """Send each route to its owner, run a local MoE, then combine at the source."""
    assert plan.group is None
    if torch.is_grad_enabled() and not states.requires_grad:
        # Even a frozen source must participate in both collective adjoints.
        states = states.detach().requires_grad_()

    experts = gate_up.shape[0]
    ids = expert_ids.flatten().long()
    owners = ids // experts
    order = owners.argsort(stable=True)
    inverse = order.argsort()
    counts = torch.bincount(owners, minlength=group.size())
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts, group=group)
    send, recv = counts.tolist(), received.tolist()

    def exchange(x: Tensor, src: list[int], dst: list[int]) -> Tensor:
        return wait_tensor(
            torch.ops._c10d_functional.all_to_all_single(
                x.contiguous(), dst, src, group.group_name
            )
        )

    k = expert_ids.size(1)
    tokens = order // k
    rows = exchange(DispatchRows.apply(states, tokens, inverse, k), send, recv)
    local_ids = exchange((ids[order] % experts)[:, None], send, recv)
    slots = None
    if adapter_slots is not None:
        slots, by_slot = exchange(adapter_slots[tokens], send, recv).sort(stable=True)
        rows, local_ids = rows[by_slot], local_ids[by_slot]

    if rows.size(0):
        y = run_moe(
            plan,
            rows,
            local_ids,
            torch.ones_like(local_ids, dtype=scores.dtype),
            gate_up,
            down,
            gate_up_bias=gate_up_bias,
            down_bias=down_bias,
            output_norm=output_norm,
            lora=lora,
            adapter_slots=slots,
            mxfp8_grad_keys=mxfp8_grad_keys,
        )
    else:
        # No GEMM on an idle owner, but keep its zero gradients and dispatch edge.
        from .torch_mlp import empty_expert_output

        norm_weight = output_norm.weight if output_norm is not None else None
        y = empty_expert_output(
            rows, gate_up, down, gate_up_bias, down_bias, norm_weight, *(lora or ())
        )

    if adapter_slots is not None:
        y = y[by_slot.argsort()]
    returned = exchange(y, recv, send)
    return CombineRows.apply(returned, order, inverse, scores)
