"""Inkling-2's sigmoid router and frozen, mixed-precision expert banks."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from safetensors import safe_open

    from loom.kernels.moe import cute_mlp
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.rounding import RoundingKey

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


class _Experts(ExpertBank):
    activation = MoEActivation.SOFTCAPPED_SWIGLU
    w13_weight: BlockScaledTensor
    w2_weight: BlockScaledTensor
    w13: tuple[cute_mlp.ExpertBank, ...]
    w2: tuple[cute_mlp.ExpertBank, ...]

    def __init__(
        self,
        config: Inkling2Config,
        layer_idx: int,
        expert_range: tuple[int, int] | None,
    ) -> None:
        h, i = config.hidden_size, config.intermediate_size
        super().__init__(h, i, config.n_routed_experts, expert_range)
        start, stop = self.expert_range
        count = stop - start
        self.logical_layers = config.logical_layers(layer_idx)
        self.forward_dtype = config.expert_dtype(layer_idx)
        self.backward_dtype = DType.MXFP8
        nvfp4 = self.forward_dtype == DType.NVFP4
        for name, rows, cols in (("w13_weight", 2 * i, h), ("w2_weight", h, i)):
            shape = (count, rows)
            weight = BlockScaledTensor(
                torch.zeros(
                    *shape,
                    cols // 2 if nvfp4 else cols,
                    dtype=torch.uint8 if nvfp4 else torch.float8_e4m3fn,
                ),
                torch.zeros(
                    *shape,
                    cols // (16 if nvfp4 else 32),
                    dtype=torch.float8_e4m3fn if nvfp4 else torch.uint8,
                ),
                torch.zeros(count, dtype=torch.float32) if nvfp4 else None,
                format=self.forward_dtype,
            )
            self.register_parameter(name, nn.Parameter(weight, requires_grad=False))

    # Keep the native checkpoint names for packed weights and rounding keys.
    @property
    def down_weight(self) -> nn.Parameter:
        return self.get_parameter("w2_weight")

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        yield self, "w13_weight"
        yield self, "w2_weight"
        yield from self.sharded_lora_leaves()

    def operand(
        self, weight: BlockScaledTensor, grad_key: RoundingKey | None
    ) -> InklingPackedWeight | NativeMXFP8Weight | NativeNVFP4Weight:
        packed = InklingPackedWeight(
            weight.format, weight.blocks, weight.scales, weight.expert_scales
        )
        if self.forward_dtype == DType.BF16:
            return packed

        if weight.format == DType.NVFP4:
            from loom.kernels.moe.weights.blockscaled import NativeNVFP4Weight

            return NativeNVFP4Weight.prepare(packed, grad_key=grad_key)
        from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight

        return NativeMXFP8Weight.prepare(packed, grad_key=grad_key)

    def prepare_operands(self, key: RoundingKey | None) -> None:
        device = self.w13_weight.device
        native = device.type == "cuda" and require_training_gpu(device) == "blackwell"
        self.forward_dtype = self.w13_weight.format if native else DType.BF16
        self.backward_dtype = DType.MXFP8 if native else DType.BF16
        self.w13 = self.pass_operands(self.w13_weight, "w13_weight", key)
        self.w2 = self.pass_operands(self.w2_weight, "w2_weight", key)

    def pass_operands(
        self, weight: BlockScaledTensor, name: str, key: RoundingKey | None
    ) -> tuple[cute_mlp.ExpertBank, ...]:
        layers = self.logical_layers
        if key is None:
            return (self.operand(weight, None),) * len(layers)

        def site(i: int) -> RoundingKey:
            return key.site(f"experts.{i}").site(name)

        # Share forward weights across passes, each with its own rounding key.
        first = self.operand(weight, site(layers[0]))
        assert not isinstance(first, InklingPackedWeight)
        return (first, *(replace(first, grad_key=site(i)) for i in layers[1:]))

    def operands(
        self, pass_index: int = 0
    ) -> tuple[cute_mlp.ExpertBank, cute_mlp.ExpertBank]:
        if self.moe_plan is None:
            raise RuntimeError("prepare the Inkling-2 experts before running the model")
        return self.w13[pass_index], self.w2[pass_index]

    def forward(
        self, x: Tensor, indices: Tensor, scores: Tensor, *, pass_index: int = 0
    ) -> Tensor:
        operands = self.operands(pass_index)
        assert self.moe_plan is not None
        return self.run(self.moe_plan, x, indices, scores, *operands)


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
        self.experts = _Experts(config, layer_idx, expert_range)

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
        for name in ("w13_weight", "w2_weight"):
            key = f"{prefix}.{name}"
            if key not in keys:
                continue
            target: BlockScaledTensor = getattr(self.experts, name)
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
        rows = x.reshape(-1, x.size(-1))
        ids, scores = self.gate(rows)
        return self.experts(rows, ids, scores, pass_index=pass_index).view_as(x)
