"""Qwen's routed SwiGLU experts and sigmoid-gated shared expert."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.moe.routing.router import softmax_topk

from ..moe import ExpertBank
from .mlp import MLP, MLPConfig


class MoEConfig(MLPConfig, Protocol):
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int


class _Router(nn.Module):
    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.normalize = getattr(config, "norm_topk_prob", True)
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size), requires_grad=False
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = F.linear(x, self.weight)
        scores, indices = softmax_topk(logits, self.top_k)
        if self.normalize:
            scores = scores / scores.sum(dim=-1, keepdim=True)
        return logits, scores.to(logits.dtype), indices


@torch.compile(fullgraph=True, dynamic=True)
def _gate_dot(rows: Tensor, weight: Tensor) -> Tensor:
    # GEMV may change its reduction order with the number of rows. Fix the
    # reduction width and fuse the FP32 product to avoid a wide temporary.
    torch._dynamo.mark_static(rows, -1)
    return (rows.float() * weight.float()).sum(-1, keepdim=True).to(rows.dtype)


class _SharedGate(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        if input.is_cuda and input.dtype == self.weight.dtype == torch.bfloat16:
            return _gate_dot(input, self.weight)
        return super().forward(input)


def _add_shared(routed: Tensor, shared: Tensor, gate: Tensor) -> Tensor:
    if torch.compiler.is_compiling():
        for x in (routed, shared, gate):
            torch._dynamo.mark_static(x, -1)
    return routed + shared * gate


_compiled_add_shared = torch.compile(
    _add_shared, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class SparseMoE(nn.Module):
    def __init__(
        self, config: MoEConfig, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.gate = _Router(config)
        self.experts = ExpertBank(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            expert_range,
        )
        self.shared_expert = MLP(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = _SharedGate(config.hidden_size, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.size(-1))
        shared = self.shared_expert(rows)
        # Keep sigmoid and the broadcast view outside the compiled multiply-add
        # to preserve PyTorch's sigmoid backward and gate-gradient reduction order.
        gate = self.shared_expert_gate(rows).sigmoid().expand_as(shared)
        _, scores, indices = self.gate(rows)
        routed = self.experts(rows, indices, scores)
        add_shared = _compiled_add_shared if x.is_cuda else _add_shared
        return add_shared(routed, shared, gate).reshape_as(x)
