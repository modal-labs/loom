"""Inkling-2's sigmoid router and frozen, mixed-precision expert banks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.hardware import require_training_gpu
from loom.kernels.autograd import Function, FunctionCtx
from loom.kernels.moe.inkling_quant import InklingPackedWeight
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import run_document_experts

if TYPE_CHECKING:
    from safetensors import safe_open

    from loom.kernels.moe.cute_mlp import ExpertBank
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.parallelism import ExpertParallel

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
                and current_adapter_routing() is not None
            ):
                scores = _RouterProjection.apply(x, self.weight).sigmoid()
            else:
                scores = F.linear(x.float(), self.weight.float()).sigmoid()
        ids = (scores + self.bias).topk(self.topk, sorted=False).indices
        selected = scores.gather(-1, ids)
        weights = selected / (selected.sum(-1, keepdim=True) + 1e-20)
        return ids, weights * self.scale


class _Experts(BlockScaledModule):
    w13_weight: BlockScaledTensor
    w2_weight: BlockScaledTensor

    def __init__(self, config: Inkling2Config, layer_idx: int, count: int) -> None:
        super().__init__()
        self.forward_dtype = config.expert_dtype(layer_idx)
        self.backward_dtype = DType.MXFP8
        nvfp4 = self.forward_dtype == DType.NVFP4
        h, i = config.hidden_size, config.intermediate_size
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

    def operand(
        self, weight: BlockScaledTensor, grad_rng: SeedGenerator | None
    ) -> ExpertBank:
        packed = InklingPackedWeight(
            weight.format, weight.blocks, weight.scales, weight.expert_scales
        )
        if self.forward_dtype == DType.BF16:
            return packed

        if weight.format == DType.NVFP4:
            from ..fp4 import nvfp4_operand

            return nvfp4_operand(packed, grad_rng)
        from loom.kernels.moe.blockscaled import NativeMXFP8Weight

        return NativeMXFP8Weight.prepare(packed, grad_rng=grad_rng)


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
        self.expert_range = expert_range or (0, config.n_routed_experts)
        start, stop = self.expert_range
        if not 0 <= start < stop <= config.n_routed_experts:
            raise ValueError("invalid Inkling-2 checkpoint expert interval")
        self.gate = _Gate(config)
        self.experts = _Experts(config, layer_idx, stop - start)
        self.plan: MoEPlan | None = None

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.experts.parameters())

    def load_experts(self, reader: safe_open, prefix: str) -> None:
        """Read only the local rows. Small can split W13 and W2 across files."""
        if self.plan is not None:
            raise RuntimeError(
                "load frozen experts before preparing their GEMM operands"
            )

        def rows(key: str) -> Tensor:
            stored = reader.get_slice(key)
            if stored.get_shape()[0] != self.gate.weight.size(0):
                raise ValueError(f"unexpected expert count for {key}")
            return stored[slice(*self.expert_range)]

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

    def prepare(
        self,
        expert_parallel: ExpertParallel | None,
        *,
        peer_tokens: int | None = None,
        plan: MoEPlan | None = None,
        save_preactivation: DType | None = None,
        grad_rng: SeedGenerator | None = None,
    ) -> MoEPlan:
        """Prepare layer-specific operands and share routing scratch across formats."""
        group = None if expert_parallel is None else expert_parallel.group
        rank, size = (0, 1) if group is None else (group.rank(), group.size())
        total, hidden = self.gate.weight.shape
        count, remainder = divmod(total, size)
        if remainder or self.expert_range != (rank * count, (rank + 1) * count):
            raise ValueError("checkpoint expert interval does not match the EP group")
        bank = self.experts
        device = bank.w13_weight.device
        native = device.type == "cuda" and require_training_gpu(device) == "blackwell"
        compute = bank.w13_weight.format if native else DType.BF16
        bank.forward_dtype = compute
        bank.backward_dtype = DType.MXFP8 if native else DType.BF16
        self.w13 = bank.operand(bank.w13_weight, grad_rng)
        self.w2 = bank.operand(bank.w2_weight, grad_rng)
        if plan is not None:
            self.plan = plan
            return plan
        peer = None
        if peer_tokens is not None:
            peer = MoEWorkspace(
                tokens_per_rank=peer_tokens,
                topk=self.gate.topk,
                hidden=hidden,
                experts_per_rank=count,
                compute=None,
                rounding_rng=grad_rng,
            )
        self.plan = build_moe_plan(
            device,
            group=group,
            activation=MoEActivation.SOFTCAPPED_SWIGLU,
            save_preactivation=save_preactivation,
            peer=peer,
        )
        return self.plan

    def forward(self, x: Tensor, *, layer_index: int = 0) -> Tensor:
        if self.plan is None:
            raise RuntimeError("prepare the Inkling-2 experts before running the model")
        rows = x.reshape(-1, x.size(-1))
        ids, scores = self.gate(rows)
        routing = current_adapter_routing()
        if routing is not None and routing.experts is not None:
            return run_document_experts(
                self.plan,
                routing,
                rows,
                ids,
                scores,
                self.w13,
                self.w2,
                layer_index=layer_index,
                adapter=None,
            ).view_as(x)
        return run_moe(self.plan, rows, ids, scores, self.w13, self.w2).view_as(x)
