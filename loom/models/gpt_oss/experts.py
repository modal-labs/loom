"""GPT-OSS expert layout and routing through the shared MoE layer."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.hardware import training_gpu_family
from loom.kernels.moe.routing.router import gather_scores
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import ExpertBank

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.rounding_rng import SeedGenerator

    from ..decoder import Backbone
    from .packed import PackedExperts


class Experts(ExpertBank):
    """GPT-OSS adds per-expert biases and clipped SwiGLU to the shared bank."""

    activation = MoEActivation.CLIPPED_SWIGLU
    gate_up_proj_bias: nn.Parameter
    down_proj_bias: nn.Parameter
    grad_rng: SeedGenerator | None = None
    save_preactivation: DType | None = None

    def __init__(
        self, config: GptOssConfig, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            expert_range,
        )
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        yield from super().sharded_leaves()
        yield self, "gate_up_proj_bias"
        yield self, "down_proj_bias"

    def forward(self, x: Tensor, indices: Tensor, scores: Tensor) -> Tensor:
        plan = self.moe_plan
        if plan is None:
            if self.num_experts != self.total_experts:
                raise RuntimeError(
                    "reserve the peer workspace before using sharded experts"
                )
            plan = _expert_plan(self)
        factors, slots = (
            self.expert_lora.routed_factors(indices, plan.group)
            if self.expert_lora is not None
            else (None, None)
        )
        # Transformers accumulates contributions in ascending expert order.
        indices, order = indices.sort(dim=1)
        scores = gather_scores(scores, order)
        with torch.autocast(x.device.type, enabled=False):
            out = run_moe(
                plan,
                x.reshape(-1, self.hidden_size),
                indices,
                scores,
                *self.operands(),
                gate_up_bias=self.gate_up_proj_bias,
                down_bias=self.down_proj_bias,
                lora=factors,
                adapter_slots=slots,
            )
        # Keep the FSDP bank output a non-view for its pre-backward hook.
        return out if x.ndim == 2 else out.reshape_as(x)


class DenseExperts(Experts):
    """Contiguous [expert, out, in] weights with interleaved gate and up rows."""

    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__(config)
        e, h, i = self.total_experts, self.hidden_size, self.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * i, h, dtype=dtype))
        self.gate_up_proj_bias = nn.Parameter(torch.zeros(e, 2 * i, dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty(e, h, i, dtype=dtype))
        self.down_proj_bias = nn.Parameter(torch.zeros(e, h, dtype=dtype))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)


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
        logits = torch.nn.functional.linear(rows, self.weight, self.bias)
        if logits.is_cuda and logits.requires_grad and logits.ndim == 2:
            # Preserve topk's tie order. Distinct IDs let backward scatter
            # gradients directly without sorting them first.
            indices = logits.detach().topk(self.top_k, dim=-1).indices
            scores = gather_scores(logits, indices)
        else:
            scores, indices = logits.topk(self.top_k, dim=-1)
        return logits, scores.softmax(-1), indices


class MLP(nn.Module):
    experts: DenseExperts | PackedExperts

    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.router = Router(config, dtype)
        self.experts = DenseExperts(config, dtype)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.size(-1))
        _, scores, indices = self.router(rows)
        # Dispatch inside the expert bank, after its FSDP all-gather.
        return self.experts(rows, indices, scores).reshape_as(x)


def _expert_plan(
    bank: Experts,
    peer: MoEWorkspace | None = None,
    group: dist.ProcessGroup | None = None,
) -> MoEPlan:
    if (bank.alpha, bank.limit) != (1.702, 7):
        raise ValueError("GPT-OSS activation requires alpha=1.702 and limit=7")
    bf16 = bank.down_proj_bias.dtype == torch.bfloat16
    return build_moe_plan(
        bank.down_proj_bias.device,
        group=group,
        backend="auto" if peer or bf16 else "torch",
        activation=bank.activation,
        ordered_bf16_sum=bf16,
        save_preactivation=bank.save_preactivation,
        peer=peer,
    )


def prepare_expert_plan(
    backbone: Backbone[GptOssConfig, MLP],
    *,
    peer: MoEWorkspace | None = None,
    group: dist.ProcessGroup | None = None,
) -> MoEPlan:
    """All decoder layers share one workspace and the checkpoint's gating rules."""
    plan = _expert_plan(backbone.layers[0].mlp.experts, peer, group)
    for layer in backbone.layers:
        layer.mlp.experts.moe_plan = plan
    return plan


def configure_experts(
    backbone: Backbone[GptOssConfig, MLP], *, compute: DType = DType.BF16
) -> DType:
    """Configure resident projections and return their actual GEMM arithmetic."""
    from .packed import PackedExperts, packed_expert_formats

    compute = DType(compute)
    banks = [layer.mlp.experts for layer in backbone.layers]
    plan = banks[0].moe_plan
    if plan is not None and plan.uses_peer:
        raise ValueError("close the peer workspace before changing expert kernels")
    first = banks[0]
    packed = isinstance(first, PackedExperts)
    if any(isinstance(bank, PackedExperts) != packed for bank in banks):
        raise ValueError("GPT-OSS requires uniform expert storage")
    if compute not in (DType.BF16, DType.MXFP4, DType.NVFP4, DType.MXFP8):
        raise ValueError(f"unsupported expert compute dtype {compute}")
    if compute != DType.BF16 and not packed:
        raise ValueError("block-scaled experts require packed checkpoint weights")

    family = training_gpu_family(first.down_proj_bias.device)
    if packed:
        storage, compute = packed_expert_formats(compute, family)
        for bank in banks:
            assert isinstance(bank, PackedExperts)
            bank.prepare_storage(storage)
            if bank.forward_dtype != compute:
                bank.clear_native_operands()
            bank.forward_dtype = compute
    # CPU reference models may still change dtype after loading.
    if family is not None and first.num_experts == first.total_experts:
        prepare_expert_plan(backbone)
    return compute
