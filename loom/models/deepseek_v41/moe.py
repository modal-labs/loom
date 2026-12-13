"""DeepSeek's bias-corrected router, shared expert and MXFP4 expert bank."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.gated_mlp import gated_mlp
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from loom.kernels.moe.blockscaled import NativeMXFP4Weight
    from loom.kernels.rounding_rng import SeedGenerator

    from .checkpoint import DeepseekV41Config
    from .model import LayerRouting


class Router(nn.Module):
    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size)
        )
        self.bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.top_k = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor

    def forward(
        self, x: Tensor, routing: LayerRouting | None = None
    ) -> tuple[Tensor, Tensor]:
        scores = F.softplus(F.linear(x.float(), self.weight.float())).sqrt()
        # A near tie must never change EP ownership during checkpoint replay.
        # Recompute the differentiable scores for the original expert IDs.
        if routing is not None and routing.experts is not None:
            indices = routing.experts
        else:
            with torch.no_grad():
                indices = (scores + self.bias).topk(self.top_k, dim=-1).indices
            if routing is not None:
                routing.experts = indices
        chosen = scores.gather(1, indices)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, indices


class SharedExpert(nn.Module):
    def __init__(self, c: DeepseekV41Config) -> None:
        super().__init__()
        h, i = c.hidden_size, c.moe_intermediate_size
        self.w1 = nn.Linear(h, i, bias=False)
        self.w2 = nn.Linear(i, h, bias=False)
        self.w3 = nn.Linear(h, i, bias=False)
        self.save_preactivation: DType | None = None

    def forward(self, x: Tensor) -> Tensor:
        return gated_mlp(
            x,
            self.w1,
            self.w3,
            self.w2,
            clamped=True,
            save_preactivation=self.save_preactivation,
        )


class Experts(ExpertBank):
    activation = MoEActivation.CLAMPED_SWIGLU
    backward_dtype = DType.MXFP8
    grad_rng: SeedGenerator | None = None
    _sharded = False

    def __init__(
        self, c: DeepseekV41Config, expert_range: tuple[int, int] | None
    ) -> None:
        h, i = c.hidden_size, c.moe_intermediate_size
        super().__init__(h, i, c.n_routed_experts, expert_range)
        self.allocate()

    def allocate(self, device: torch.device | None = None) -> None:
        start, stop = self.expert_range
        h, i = self.hidden_size, self.intermediate_size
        for name, n, k in (("gate_up_proj", 2 * i, h), ("down_proj", h, i)):
            shape = (stop - start, n, k // 32)
            packed = BlockScaledTensor(
                torch.empty((*shape, 16), dtype=torch.uint8, device=device),
                torch.empty(shape, dtype=torch.uint8, device=device),
                format=DType.MXFP4,
            )
            setattr(self, name, nn.Parameter(packed, requires_grad=False))

    def prepare_for_fsdp(self) -> None:
        self._sharded = True
        self.__dict__.pop("_prepared", None)

    def _operand(self, name: str) -> NativeMXFP4Weight:
        from loom.kernels.moe.blockscaled import NativeMXFP4Weight

        def load() -> NativeMXFP4Weight:
            weight: BlockScaledTensor = getattr(self, name)
            return NativeMXFP4Weight.from_checkpoint(
                *weight.parts, grad_rng=self.grad_rng
            )

        value = load()
        return replace(value, reload=load) if self._sharded else value

    def operands(self) -> tuple[NativeMXFP4Weight, NativeMXFP4Weight]:
        def prepare() -> tuple[NativeMXFP4Weight, NativeMXFP4Weight]:
            return self._operand("gate_up_proj"), self._operand("down_proj")

        if self._sharded:
            return prepare()
        # Scales are permuted once, the E2M1 data aliases checkpoint bytes.
        stamp = (
            id(self.grad_rng),
            *(
                (id(t), t._version)
                for p in self.parameters(recurse=False)
                if isinstance(p, BlockScaledTensor)
                for t in p.parts
            ),
        )
        if getattr(self, "_stamp", None) != stamp or not hasattr(self, "_prepared"):
            self._prepared = prepare()
            self._stamp = stamp
        return self._prepared


class MoE(nn.Module):
    def __init__(
        self, c: DeepseekV41Config, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.gate = Router(c)
        self.shared_experts = SharedExpert(c)
        self.experts = Experts(c, expert_range)

    def forward(self, x: Tensor, routing: LayerRouting | None = None) -> Tensor:
        rows = x.flatten(0, 1)
        weights, indices = self.gate(rows, routing)
        shared = self.shared_experts(rows)
        return (self.experts(rows, indices, weights) + shared).view_as(x)
