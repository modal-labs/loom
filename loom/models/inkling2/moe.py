"""Inkling-2's sigmoid router and frozen, mixed-precision expert banks."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.expert_balance import BalanceableRouter, record_experts
from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.moe.routing.router import topk_ids
from loom.layers.moe_config import MoEActivation

from ..moe import ExpertBank

if TYPE_CHECKING:
    from .checkpoint import Inkling2Config


class _RouterProjection(Function):
    """Accumulate frozen BF16 router projections in a fixed FP32 order."""

    @staticmethod
    def forward(ctx: FunctionCtx[Tensor], x: Tensor, weight: Tensor) -> Tensor:
        ctx.save_for_backward(weight)
        # Inkling's sampler sums 1,024-column partials for wide projections.
        # A full FP32 GEMM can choose different splits as the prefix grows.
        experts, width = weight.shape
        rows = x.reshape(-1, width)
        block = 1024 if width >= 2560 and experts not in (1, 2, 4) else width
        scores = torch.mm(rows[:, :block], weight[:, :block].T, out_dtype=torch.float32)
        for start in range(block, width, block):
            cols = slice(start, start + block)
            scores.add_(
                torch.mm(rows[:, cols], weight[:, cols].T, out_dtype=torch.float32)
            )
        return scores.view(*x.shape[:-1], experts)

    @staticmethod
    def backward(ctx: FunctionCtx[Tensor], grad: Tensor) -> tuple[Tensor, None]:
        (weight,) = ctx.saved_tensors
        return (grad @ weight.float()).to(weight.dtype), None


class _Gate(nn.Module, BalanceableRouter):
    def __init__(self, config: Inkling2Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.scale = config.route_scale
        self.weight = nn.Parameter(
            torch.zeros(config.n_routed_experts, config.hidden_size),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )

    @property
    @override
    def balance_is_trainable(self) -> bool:
        return self.weight.requires_grad

    @property
    @override
    def balance_selection_bias(self) -> nn.Parameter:
        return self.bias

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # Load-balancing bias affects selection only. Keep the score gradient
        # to the router input even though the router itself is frozen.
        # Autocast can narrow even explicitly FP32 operands and change top-k.
        with torch.autocast(x.device.type, enabled=False):
            if (
                x.is_cuda
                and x.dtype == self.weight.dtype == torch.bfloat16
                and not self.weight.requires_grad
            ):
                scores = _RouterProjection.apply(x, self.weight).sigmoid()
            else:
                scores = F.linear(x.float(), self.weight.float()).sigmoid()
        corrected = scores.detach() + self.bias
        ids = topk_ids(corrected, self.top_k)
        if self.training:
            record_experts(self, corrected, ids)
        selected = scores.gather(-1, ids)
        weights = selected / (selected.sum(-1, keepdim=True) + 1e-20)
        return ids, weights * self.scale


class MoE(nn.Module):
    def __init__(
        self,
        config: Inkling2Config,
        layer_idx: int,
        *,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if (config.mlp_gate_softcap, config.mlp_up_softcap) != (4.0, 25.0):
            raise ValueError("Inkling-2 SwiGLU requires gate/up softcaps of 4 and 25")
        self.gate = _Gate(config)
        self.experts = ExpertBank(
            config.hidden_size,
            config.intermediate_size,
            config.n_routed_experts,
            expert_range,
            weight_format=config.expert_dtype(layer_idx),
            activation=MoEActivation.SOFTCAPPED_SWIGLU,
            zero=True,
        )

    def forward(self, x: Tensor, pass_index: int = 0) -> Tensor:
        if self.experts.moe_plan is None:
            raise RuntimeError("prepare the Inkling-2 experts before running the model")
        rows = x.reshape(-1, x.size(-1))
        ids, scores = self.gate(rows)
        return self.experts(rows, ids, scores, pass_index=pass_index).view_as(x)
