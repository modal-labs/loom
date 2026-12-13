"""Packed Gated DeltaNet scans with optional context-parallel state exchange."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loom.hardware import training_gpu_family

from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from flash_qla.ops.gated_delta_rule.chunk import FlashQLACPContext


class _FrozenProjection(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor], x: Tensor, weight: Tensor, delta: Tensor
    ) -> Tensor:
        from ..quack import bf16_residual

        ctx.save_for_backward(weight)
        result = bf16_residual(
            x.flatten(0, 1), weight.T, delta.flatten(0, 1), tuned=False
        )
        return result["D"].view_as(delta)

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor], grad: Tensor
    ) -> tuple[Tensor | None, None, Tensor]:
        (weight,) = ctx.saved_tensors
        return grad @ weight if ctx.needs_input_grad[0] else None, None, grad


def project_with_delta(x: Tensor, weight: Tensor, delta: Tensor) -> Tensor:
    """Add a BF16 adapter update in the frozen GEMM's epilogue."""
    if (
        x.ndim == 3
        and x.numel()
        and not weight.requires_grad
        and x.dtype == weight.dtype == delta.dtype == torch.bfloat16
        and all(d % 8 == 0 for d in weight.shape)
        and all(
            t.is_contiguous() and t.storage_offset() % 8 == 0
            for t in (x, weight, delta)
        )
        and training_gpu_family(x.device) == "blackwell"
    ):
        return _FrozenProjection.apply(x, weight, delta)
    return torch.nn.functional.linear(x, weight) + delta


def _flash_context(context: FLACPContext, value_heads: int) -> FlashQLACPContext:
    from flash_qla.ops.gated_delta_rule.chunk import build_cp_context

    # FlashQLA can split long local documents across SMs. Its global builder
    # assumes equal CP shards, so keep Loom's exact inter-rank boundaries.
    assert context.cu_seqlens is not None
    local = build_cp_context(
        context.cu_seqlens,
        cu_seqlens_cpu=context.cu_seqlens_cpu,
        enable_inter=False,
        num_v_heads=value_heads,
    )
    return replace(
        local,
        is_inter=True,
        group=context.group,
        cu_seqlens=context.cu_seqlens,
        cu_seqlens_cpu=context.cu_seqlens_cpu,
        is_first_rank=context.is_first_rank,
        is_last_rank=context.is_last_rank,
        pre_num_ranks=context.pre_num_ranks,
        post_num_ranks=context.post_num_ranks,
    )


def gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    cu: Tensor | None,
    cpu: Tensor | None,
    context: FLACPContext | None,
) -> Tensor:
    if (
        q.size(-1) == v.size(-1) == 128
        and q.dtype == torch.bfloat16
        and training_gpu_family(q.device) == "blackwell"
    ):
        from fla.ops.common.gate import fused_beta_sigmoid
        from fla.ops.gated_delta_rule.gate import fused_gdn_gate
        from flash_qla import chunk_gated_delta_rule as flash_scan

        # FlashQLA expects the FP32 log decay and update probability.
        out, _ = flash_scan(
            q,
            k,
            v,
            g=fused_gdn_gate(a, log_decay, dt_bias),
            beta=fused_beta_sigmoid(b),
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            cp_context=_flash_context(context, v.size(-2))
            if context is not None
            else None,
        )
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        out, _ = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            A_log=log_decay,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cpu,
            cp_context=context,
        )
    return out
