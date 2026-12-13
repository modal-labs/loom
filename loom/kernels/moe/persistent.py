"""Expert-parallel SwiGLU MoE training using NVIDIA's optional persistent CuTe MoK kernels.

The NVIDIA programs overlap EP dispatch, expert GEMMs and combine within each
direction. Preparing a plan compiles for the selected NVLink group. The operator
also launches the library's scheduler, staging, barriers and output epilogues.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from loom.layers.moe_config import MoEActivation

from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from cudnn.moe_ep._cutemok.functional import CuteMoKWorkspace
    from cudnn.moe_ep.cutemok import (
        CuteMoKConfig,
        CuteMoKForwardContext,
        CuteMoKPlan,
        CuteMoKSchedule,
    )

    from .inkling_quant import InklingPackedWeight


@dataclass
class PersistentPlan:
    plan: CuteMoKPlan
    config: CuteMoKConfig
    local_allocations: tuple[Tensor, ...]
    softcaps: tuple[float, float] | None
    group: dist.ProcessGroup
    activation: MoEActivation


def _normalize_local_addresses(workspace: CuteMoKWorkspace) -> tuple[Tensor, ...]:
    # NCCL registers symmetric windows using a different local virtual address
    # from the allocating Torch tensor. CuTe MoK checks each local tensor
    # against its peer table. Use NCCL's view of the same physical allocation,
    # retaining the original owner for the entire plan's lifetime.
    owners = []
    for name in (
        "x_buffer",
        "combine_buffer",
        "d_y_buffer",
        "d_x_routed_buffer",
        "router_weight_buffer",
        "d_router_weight_buffer",
        "barrier_buffer",
    ):
        tensor = getattr(workspace, name)
        local_address = getattr(workspace, name + "_ptrs")[workspace.ep_rank]
        if tensor.data_ptr() != local_address:
            handle = getattr(workspace, name + "_handle")
            view = handle.get_buffer(
                workspace.ep_rank, tuple(tensor.shape), tensor.dtype
            )
            if view.data_ptr() != local_address:
                raise RuntimeError(
                    "NCCL local window view disagrees with the peer pointer table"
                )
            owners.append(tensor)
            setattr(workspace, name, view)
    return tuple(owners)


def prepare(
    group: dist.ProcessGroup,
    device: torch.device | str | int,
    *,
    max_tokens_per_rank: int,
    num_local_experts: int,
    topk: int,
    hidden: int,
    intermediate: int,
    activation: str | MoEActivation = MoEActivation.SWIGLU,
    precision: str = "bf16",
) -> PersistentPlan:
    """Collectively prepare once per shape, before timing or graph capture.

    Pass an initialized NCCL process group (including for EP1). Both standard
    SwiGLU and softcapped SwiGLU use bias-free expert projections.

    Multi-host EP requires a single NVLink fabric with symmetric peer-addressable
    buffers. On Modal, set torch.distributed._symmetric_memory.set_backend("NCCL")
    before allocating the first symmetric tensor in each process.
    """
    activation = MoEActivation(activation)
    if activation not in (MoEActivation.SWIGLU, MoEActivation.SOFTCAPPED_SWIGLU):
        raise ValueError(f"CuTe MoK does not implement {activation.value}")
    softcaps = (4.0, 25.0) if activation is MoEActivation.SOFTCAPPED_SWIGLU else None
    from cudnn.moe_ep.cutemok import CuteMoKConfig, cutemok_prepare

    if max_tokens_per_rank < 512 or max_tokens_per_rank % 256:
        raise ValueError("CuTe MoK needs a maximum token count >=512 divisible by 256")
    config = CuteMoKConfig(
        macrobatch_size=min(
            131072, ((max_tokens_per_rank * topk + 4095) // 4096) * 4096
        ),
        all_gather_top_experts_chunk_bytes=gcd(2048, 256 * topk * 4),
    )
    plan = cutemok_prepare(
        config,
        group,
        device=torch.device(device),
        max_tokens_per_rank=max_tokens_per_rank,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_local_experts=num_local_experts,
        topk=topk,
        has_shared=False,
        situ=softcaps is not None,
        backward=True,
        routed_precision=precision,
    )
    return PersistentPlan(
        plan,
        config,
        _normalize_local_addresses(plan.workspace),
        softcaps,
        group,
        activation,
    )


class _PersistentCtx(FunctionCtx):
    plan: PersistentPlan
    schedule: CuteMoKSchedule
    context: CuteMoKForwardContext


class _Persistent(Function):
    @staticmethod
    def forward(
        ctx: _PersistentCtx,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        plan: PersistentPlan,
    ) -> Tensor:
        from cudnn.moe_ep.cutemok import cutemok_forward, cutemok_quantize_weights

        weights = (gate, up, down)
        if plan.plan.routed_precision == "mxfp8":
            packed = cutemok_quantize_weights(*weights)
            weights = packed["forward_weights"]
            backward_tensors = tuple(
                v for chunk in packed["backward_weights"] for v in chunk
            )
        else:
            backward_tensors = weights
        result = cutemok_forward(
            x,
            ids,
            scores,
            None,
            None,
            None,
            *weights,
            plan=plan.plan,
            config=plan.config,
            situ_beta=plan.softcaps,
        )
        ctx.save_for_backward(x, scores, *backward_tensors)
        ctx.schedule = result["schedule"]
        ctx.context = result["forward_context"]
        ctx.plan = plan
        return result["output"]

    @staticmethod
    def backward(
        ctx: _PersistentCtx, dy: Tensor
    ) -> tuple[Tensor, None, Tensor, Tensor, Tensor, Tensor, None]:
        from cudnn.moe_ep.cutemok import cutemok_backward

        x, scores, *saved = ctx.saved_tensors
        if ctx.plan.plan.routed_precision == "mxfp8":
            # Each gate/up uses row and column payload/scale pairs. Down only
            # reads column-quantized weights for its input gradient.
            weights = (tuple(saved[:4]), tuple(saved[4:8]), tuple(saved[8:]))
        else:
            weights = saved
        result = cutemok_backward(
            dy.contiguous(),
            x,
            scores,
            None,
            None,
            None,
            *weights,
            ctx.schedule,
            ctx.context,
            plan=ctx.plan.plan,
            config=ctx.plan.config,
        )
        return (
            result["d_x"],
            None,
            result["d_router_weights"],
            result["d_w_routed_gate"],
            result["d_w_routed_up"],
            result["d_w_routed_down"],
            None,
        )


def persistent_moe(
    x: Tensor,
    ids: Tensor,
    scores: Tensor,
    gate_up: Tensor | InklingPackedWeight,
    down: Tensor | InklingPackedWeight,
    *,
    plan: PersistentPlan,
    lora: tuple[Tensor, ...] | None = None,
) -> Tensor:
    """Apply top-k routed experts and return combined BF16 rows on each source.

    Input shapes are [T,H], [T,k], [T,k], [E,2I,H] interleaved, [E,H,I].
    Packed bases decode for this call. With LoRA, form BF16 effective weights
    before the megakernel. Autograd contracts the full BF16 expert weight
    gradients into the six LoRA factors. Each effective matrix rounds in BF16
    before projection, which differs from adding separately rounded outputs.
    With precision='mxfp8' the effective matrices are quantized rowwise for
    forward and columnwise for backward. CuTe MoK's BF16 dW supplies a
    straight-through gradient. Native MXFP8 router gradients require positive
    active route scores, when differentiating the router. The caller reduces
    replicated factor gradients across its EP group.
    """
    if ids.dtype not in (torch.int32, torch.int64) or not scores.is_floating_point():
        raise ValueError("expected integer expert IDs and floating-point route scores")
    if scores.requires_grad and plan.plan.routed_precision == "mxfp8":
        torch._assert_async(
            ((scores > 0) | (ids == -1)).all(),
            "CuTe MoK MXFP8 router gradients require positive active scores",
        )
    if not isinstance(gate_up, torch.Tensor):
        gate_up = gate_up.dequantize()
    if not isinstance(down, torch.Tensor):
        down = down.dequantize()
    gate, up = gate_up[:, ::2], gate_up[:, 1::2]
    if lora is not None:
        ga, gb, ua, ub, da, db = (value.to(torch.bfloat16) for value in lora)
        gate = gate + gb @ ga
        up = up + ub @ ua
        down = down + db @ da
    return _Persistent.apply(
        x.contiguous(),
        ids.to(torch.int32).contiguous(),
        scores.float().contiguous(),
        gate.contiguous(),
        up.contiguous(),
        down.contiguous(),
        plan,
    )
