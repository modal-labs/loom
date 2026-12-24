"""GPT-OSS expert layout and routing through the shared MoE layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.kernels.moe.routing.router import gather_scores
from loom.layers.linear import linear_batch_invariant
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from transformers import GptOssConfig


def make_experts(
    config: GptOssConfig,
    dtype: torch.dtype = torch.bfloat16,
    expert_range: tuple[int, int] | None = None,
    *,
    packed: bool = False,
    device: torch.device | str | None = None,
) -> ExpertBank:
    """GPT-OSS uses interleaved gate/up rows, clipped SwiGLU and expert biases."""
    if (config.swiglu_alpha, config.swiglu_limit) != (1.702, 7):
        raise ValueError("GPT-OSS activation requires alpha=1.702 and limit=7")
    bank = ExpertBank(
        config.hidden_size,
        config.intermediate_size,
        config.num_local_experts,
        expert_range,
        weight_format=DType.MXFP4 if packed else DType.BF16,
        activation_format=DType.MXFP8 if packed else None,
        activation=MoEActivation.CLIPPED_SWIGLU,
        bias=True,
        dtype=dtype,
        device=device,
    )
    if packed:
        # Decode on demand until training selects the native Blackwell kernels.
        bank.forward_dtype = DType.BF16
    else:
        bank.requires_grad_(True)
        nn.init.normal_(bank.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(bank.down_proj, std=config.initializer_range)
    return bank


class Router(nn.Module):
    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.weight = nn.Parameter(
            torch.empty(config.num_local_experts, config.hidden_size, dtype=dtype)
        )
        self.bias = nn.Parameter(torch.empty(config.num_local_experts, dtype=dtype))
        nn.init.normal_(self.weight, std=config.initializer_range)
        nn.init.normal_(self.bias, std=config.initializer_range)

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = linear_batch_invariant(rows, self.weight, self.bias)
        if logits.is_cuda and logits.requires_grad and logits.ndim == 2:
            # Preserve topk's tie order. Distinct IDs let backward scatter
            # gradients directly without sorting them first.
            indices = logits.detach().topk(self.top_k, dim=-1).indices
            scores = gather_scores(logits, indices)
        else:
            scores, indices = logits.topk(self.top_k, dim=-1)
        return logits, scores.softmax(-1), indices


class MLP(nn.Module):
    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.router = Router(config, dtype)
        self.experts = make_experts(config, dtype)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.size(-1))
        _, scores, indices = self.router(rows)
        # Dispatch inside the expert bank, after its FSDP all-gather.
        with torch.autocast(x.device.type, enabled=False):
            out = self.experts(rows, indices, scores)
        return out.reshape_as(x)
