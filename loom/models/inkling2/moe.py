"""Inkling-2's sigmoid router and frozen, mixed-precision expert banks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from safetensors import safe_open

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


class _Gate(nn.Module):
    def __init__(self, config: Inkling2Config) -> None:
        super().__init__()
        self.topk = config.num_experts_per_tok
        self.scale = config.route_scale
        self.weight = nn.Parameter(
            torch.zeros(config.n_routed_experts, config.hidden_size),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )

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
        ids = (scores + self.bias).topk(self.topk, sorted=False).indices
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

    def checkpoint_projections(self) -> dict[str, nn.Parameter]:
        return {
            "w13_weight": self.experts.gate_up_proj,
            "w2_weight": self.experts.down_proj,
        }

    def load_experts(self, reader: safe_open, prefix: str) -> None:
        """Read only the local rows. Small can split W13 and W2 across files."""
        if self.experts.moe_plan is not None:
            raise RuntimeError(
                "load frozen experts before preparing their GEMM operands"
            )

        def rows(key: str) -> Tensor:
            stored = reader.get_slice(key)
            if stored.get_shape()[0] != self.gate.weight.size(0):
                raise ValueError(f"unexpected expert count for {key}")
            return stored[slice(*self.experts.expert_range)]

        keys = set(reader.keys())
        for name, target in self.checkpoint_projections().items():
            key = f"{prefix}.{name}"
            if key not in keys:
                continue
            assert isinstance(target, BlockScaledTensor)
            nvfp4 = target.format == DType.NVFP4
            packed = InklingPackedWeight.from_checkpoint(
                target.format,
                rows(key),
                rows(f"{key}_scale"),
                amax=rows(f"{key}_amax") if nvfp4 else None,
                outer_scale_denominator=reader.get_tensor(
                    f"{key}_outer_scale_denominator"
                )
                if nvfp4
                else None,
            )
            target.copy_(
                BlockScaledTensor(
                    packed.values,
                    packed.block_scales,
                    packed.expert_scales,
                    format=target.format,
                )
            )

    def forward(self, x: Tensor, pass_index: int = 0) -> Tensor:
        if self.experts.moe_plan is None:
            raise RuntimeError("prepare the Inkling-2 experts before running the model")
        rows = x.reshape(-1, x.size(-1))
        ids, scores = self.gate(rows)
        return self.experts(rows, ids, scores, pass_index=pass_index).view_as(x)
