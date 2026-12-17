"""GPT-OSS expert layout and routing through the shared MoE layer."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.hardware import training_gpu_family
from loom.kernels.moe.router import gather_scores
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.numerics import DType

from ..moe import expert_operands, run_document_experts
from .packed import PackedExperts, packed_expert_formats

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.kernels.rounding_rng import SeedGenerator

    from .model import Backbone


class DenseExperts(nn.Module):
    """Checkpoint tensors use [expert, input, output] with interleaved gate and up."""

    expert_lora: ExpertLoRA
    layer_index: int
    moe_plan: MoEPlan | None = None
    expert_group: dist.ProcessGroup | None = None
    grad_rng: SeedGenerator | None = None
    save_preactivation: DType | None = None

    def __init__(self, config: GptOssConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_experts = e = config.num_local_experts
        self.hidden_size = h = config.hidden_size
        self.intermediate_size = i = config.intermediate_size
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit
        self.gate_up_proj = nn.Parameter(torch.empty(e, h, 2 * i, dtype=dtype))
        self.gate_up_proj_bias = nn.Parameter(torch.zeros(e, 2 * i, dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty(e, i, h, dtype=dtype))
        self.down_proj_bias = nn.Parameter(torch.zeros(e, h, dtype=dtype))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)

    def forward(
        self,
        hidden_states: Tensor,
        router_indices: Tensor,
        routing_weights: Tensor,
    ) -> Tensor:
        return routed_forward(self, hidden_states, router_indices, routing_weights)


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


def attach_expert_lora(
    bank: DenseExperts | PackedExperts,
    rank: int,
    *,
    num_adapters: int = 1,
    slot_ranks: tuple[int, ...] | None = None,
) -> None:
    """Attach to a frozen GPT-OSS expert bank without replacing its base tensors."""
    if rank < 1 or hasattr(bank, "expert_lora"):
        raise ValueError(
            "Expected a positive rank and an unadapted GPT-OSS expert bank"
        )
    if any(p.requires_grad for p in bank.parameters()):
        raise ValueError("Freeze the GPT-OSS expert bank before attaching adapters")
    bank.expert_lora = ExpertLoRA(
        bank.hidden_size,
        bank.intermediate_size,
        bank.num_experts,
        rank,
        bank.down_proj_bias.device,
        num_adapters=num_adapters,
        slot_ranks=slot_ranks,
    )


def _expert_leaves(bank: nn.Module) -> Iterator[tuple[nn.Module, str]]:
    """Only these parameters have a leading expert dimension."""
    for name, _ in bank.named_parameters(recurse=False):
        yield bank, name
    adapters = getattr(bank, "expert_lora", None)
    if adapters is not None:
        for slot in range(adapters.num_adapters):
            adapter = adapters.adapter_for_slot(slot)
            for name in ("gate_B", "up_B", "down_A"):
                yield adapter, name


def expert_shards(bank: nn.Module) -> Iterator[nn.Parameter]:
    for module, name in _expert_leaves(bank):
        yield getattr(module, name)


@torch.no_grad()
def shard_experts(backbone: Backbone, group: dist.ProcessGroup) -> None:
    world, rank = group.size(), group.rank()
    total = backbone.config.num_local_experts
    if total % world:
        raise ValueError(
            f"{total} GPT-OSS experts cannot be evenly sharded over EP{world}"
        )
    count = total // world
    start = rank * count
    for layer in backbone.layers:
        bank = layer.mlp.experts
        loaded = getattr(bank, "loaded_expert_range", None)
        if loaded is not None and loaded != (start, start + count):
            raise ValueError("loaded GPT-OSS expert interval differs from the EP group")
    for layer in backbone.layers:
        bank = layer.mlp.experts
        for module, name in _expert_leaves(bank):
            param = getattr(module, name)
            if param.size(0) == total:
                # Replace the whole parameter before optimizer construction so
                # a packed projection slices both its values and its scales.
                shard = param.narrow(0, start, count).clone()
                setattr(
                    module, name, nn.Parameter(shard, requires_grad=param.requires_grad)
                )
        bank.num_experts = count
        if isinstance(bank, PackedExperts):
            bank.clear_native_operands()
        bank.expert_group = group
        bank.moe_plan = None


def _expert_plan(
    bank: DenseExperts | PackedExperts,
    peer: MoEWorkspace | None = None,
) -> MoEPlan:
    if (bank.alpha, bank.limit) != (1.702, 7):
        raise ValueError("GPT-OSS activation requires alpha=1.702 and limit=7")
    bf16 = bank.down_proj_bias.dtype == torch.bfloat16
    return build_moe_plan(
        bank.down_proj_bias.device,
        group=bank.expert_group if peer is not None else None,
        backend="auto" if peer or bf16 else "torch",
        activation="clipped_swiglu",
        ordered_bf16_sum=bf16,
        save_preactivation=bank.save_preactivation,
        peer=peer,
    )


def prepare_expert_plan(
    backbone: Backbone,
    *,
    peer: MoEWorkspace | None = None,
) -> MoEPlan:
    """All decoder layers share one workspace and the checkpoint's gating rules."""
    plan = _expert_plan(backbone.layers[0].mlp.experts, peer)
    for layer in backbone.layers:
        layer.mlp.experts.moe_plan = plan
    return plan


def routed_forward(
    self: DenseExperts | PackedExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
) -> Tensor:
    plan = self.moe_plan
    if plan is None:
        if self.expert_group is not None:
            raise RuntimeError(
                "reserve the peer workspace before using sharded experts"
            )
        plan = _expert_plan(self)
    adapter = getattr(self, "expert_lora", None)
    # HF returns the scores in top-k order. Keep each score paired with
    # its expert when sorting assignments for ordered BF16 accumulation.
    router_indices, choices = router_indices.sort(dim=1)
    active_scores = gather_scores(routing_weights, choices)
    gate_up, down = (
        self.native_projections()
        if isinstance(self, PackedExperts)
        else expert_operands(
            self.gate_up_proj.mT,
            self.down_proj.mT,
            getattr(self, "training_grad_rng", None),
        )
    )
    rows = hidden_states.reshape(-1, self.hidden_size)
    routing = current_adapter_routing()
    with torch.autocast(hidden_states.device.type, enabled=False):
        if routing is not None and routing.experts is not None:
            out = run_document_experts(
                plan,
                routing,
                rows,
                router_indices,
                active_scores,
                gate_up,
                down,
                layer_index=self.layer_index,
                adapter=adapter,
                gate_up_bias=self.gate_up_proj_bias,
                down_bias=self.down_proj_bias,
            )
        else:
            factors, slots = (
                adapter.routed_factors(router_indices, plan.group)
                if adapter is not None
                else (None, None)
            )
            out = run_moe(
                plan,
                rows,
                router_indices,
                active_scores,
                gate_up,
                down,
                gate_up_bias=self.gate_up_proj_bias,
                down_bias=self.down_proj_bias,
                lora=factors,
                adapter_slots=slots,
            )
    # Keep the FSDP bank output a non-view for its pre-backward hook.
    return out if hidden_states.ndim == 2 else out.reshape_as(hidden_states)


def configure_experts(backbone: Backbone, *, compute: DType = DType.BF16) -> DType:
    """Configure resident projections and return their actual GEMM arithmetic."""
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
    if family is not None and first.expert_group is None:
        prepare_expert_plan(backbone)
    return compute
