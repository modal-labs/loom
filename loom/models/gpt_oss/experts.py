"""Training backends for the GPT-OSS expert bank and its checkpoint layout."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from loom.layers.adapter_routing import (
    AdapterRouting,
    current_adapter_routing,
    use_adapter_routing,
)
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.numerics import DType

from .packed import PackedExperts, eager_activation

if TYPE_CHECKING:
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

    from .model import Backbone

    # GptOssExperts is decorated at runtime and Transformers exposes it as a Module.
    class DenseExperts(nn.Module):
        hidden_size: int
        intermediate_size: int
        num_experts: int
        alpha: float
        limit: float
        gate_up_proj: nn.Parameter
        gate_up_proj_bias: nn.Parameter
        down_proj: nn.Parameter
        down_proj_bias: nn.Parameter
        expert_lora: ExpertLoRA
        save_preactivation: DType | None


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
    # PackedExperts' native forward already handles the adapter. Transformers'
    # reference bank stores raw Parameters, so install our adapter-aware forward.
    if not isinstance(bank, PackedExperts) and "forward" not in vars(bank):
        bank.forward = MethodType(eager_forward, bank)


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


def _routed_mlp(mlp: GptOssMLP, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
    """CuTe routes inside the bank, after its FSDP all-gather."""
    rows = hidden_states.reshape(-1, mlp.experts.hidden_size)
    _, scores, indices = mlp.router(rows)
    return mlp.experts(rows, indices, scores).reshape_as(hidden_states), scores


def _distributed_mlp(mlp: GptOssMLP, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
    """Route token copies to their owners and mix them in HF's global expert order."""
    from loom.kernels.moe.routed_rows import DispatchRows, PermuteRows
    from loom.layers.moe import _Exchange, _invert, _plan

    bank, group = mlp.experts, mlp.experts.expert_group
    rows = hidden_states.reshape(-1, bank.hidden_size)
    _, scores, indices = mlp.router(rows)
    indices, choices = indices.sort(dim=1)
    if torch.is_grad_enabled() and not rows.requires_grad:
        # All owners enter the return and dispatch adjoints, even if one
        # source has only frozen projections or its local experts get no rows.
        rows = rows.detach().requires_grad_()
    adapters = getattr(bank, "expert_lora", None)
    nslots = adapters.num_adapters if adapters is not None else 1
    local = bank.num_experts
    routing = current_adapter_routing()
    keys = indices
    if nslots > 1:
        slots = routing.slots[:, None] if routing is not None else 0
        # For each destination, group by adapter then local expert. This lets
        # the ordinary owner-side bank use its existing per-token adapter API.
        keys = (indices // local * nslots + slots) * local + indices % local
    routes = _plan(keys, nslots * local, group)
    inverse = _invert(routes.order)
    top_k = indices.size(1)
    payload = (
        torch.cat((rows, adapters.source_gate_up(rows)), dim=1)
        if adapters is not None
        else rows
    )
    send = DispatchRows.apply(payload, routes.order // top_k, inverse, top_k)
    incoming = _Exchange.apply(send, routes.send, routes.receive, group, False)
    local_y = incoming[:, : bank.hidden_size].to(rows.dtype)
    if incoming.size(0):
        assert routes.local_order is not None
        recv_inverse = _invert(routes.local_order)
        received = PermuteRows.apply(incoming, routes.local_order, recv_inverse)
        x = received[:, : bank.hidden_size].to(rows.dtype).contiguous()
        lora_kwargs = (
            {"source_lora": received[:, bank.hidden_size :]}
            if adapters is not None
            else {}
        )
        ids = torch.arange(nslots * local, device=x.device).repeat_interleave(
            torch.diff(routes.ends, prepend=routes.ends.new_zeros(1)),
            output_size=x.size(0),
        )
        owner_routing = (
            AdapterRouting.from_tokens(ids // local, ids, nslots)
            if nslots > 1
            else None
        )
        # Each row has already been dispatched to a single expert. Apply actual
        # router weights at the source, where their gradient reaches the router.
        expert_ids = (ids % local)[:, None]
        unit_weights = x.new_ones(expert_ids.shape)
        with use_adapter_routing(owner_routing):
            y = bank(
                x,
                router_indices=expert_ids,
                routing_weights=unit_weights,
                **lora_kwargs,
            )
        local_y = PermuteRows.apply(y.reshape_as(x), recv_inverse, routes.local_order)
    elif hasattr(bank, "empty_forward"):
        local_y = bank.empty_forward(local_y)
    returned = _Exchange.apply(local_y, routes.receive, routes.send, group, False)
    values = returned.index_select(0, inverse).reshape(*indices.shape, rows.size(1))
    weighted = (values * scores.gather(1, choices).unsqueeze(-1)).to(rows.dtype)
    result = weighted[:, 0]
    for slot in range(1, top_k):
        result = result + weighted[:, slot]
    return result.reshape_as(hidden_states), scores


@torch.no_grad()
def shard_experts(backbone: Backbone, group: dist.ProcessGroup) -> None:
    world, rank = dist.get_world_size(group), dist.get_rank(group)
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
    _configure_routing(backbone)


def prepare_expert_plan(
    backbone: Backbone,
    group: dist.ProcessGroup | None,
    *,
    peer: MoEWorkspace | None = None,
) -> MoEPlan:
    """All decoder layers share one workspace and the checkpoint's gating rules."""
    bank = backbone.layers[0].mlp.experts
    plan = build_moe_plan(
        bank.down_proj_bias.device,
        group=group,
        backend="cute",
        activation="clipped_swiglu",
        ordered_bf16_sum=True,
        save_preactivation=getattr(bank, "save_preactivation", None),
        schedule="packed" if group is not None and peer is None else "serial",
        peer=peer,
    )
    for layer in backbone.layers:
        layer.mlp.experts.moe_plan = plan
    return plan


def _configure_routing(backbone: Backbone) -> None:
    """Resolve dispatch when either the expert backend or the EP mesh changes."""
    bank = backbone.layers[0].mlp.experts
    group = getattr(bank, "expert_group", None)
    cute = getattr(bank.forward, "__func__", None) is cute_forward
    if cute:
        prepare_expert_plan(backbone, group)
    for layer in backbone.layers:
        if not cute:
            layer.mlp.experts.__dict__.pop("moe_plan", None)
        if group is not None:
            dispatch = _routed_mlp if cute else _distributed_mlp
            layer.mlp.forward = MethodType(dispatch, layer.mlp)


def _dense_forward(
    self: DenseExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    matmul: Callable[..., Tensor],
    source_lora: Tensor | None,
) -> Tensor:
    """Use the original [expert, in, out] parameters and the HF top-k router scores."""
    states = hidden_states.reshape(-1, self.hidden_size)
    top_k = router_indices.size(1)
    # HF accumulates into BF16 in ascending expert order. Keep that order per
    # token, then sort the assignments globally to form contiguous expert groups.
    ordered, choices = router_indices.sort(dim=1)
    expert_ids, permutation = ordered.flatten().sort()
    token_ids = permutation // top_k
    boundaries = torch.arange(1, self.num_experts + 1, device=states.device)
    offsets = torch.searchsorted(expert_ids, boundaries).int()
    x = states.index_select(0, token_ids)
    gate_up = matmul(x, self.gate_up_proj, offs=offsets)
    gate_up = gate_up + self.gate_up_proj_bias.index_select(0, expert_ids)
    activated, down_delta = eager_activation(
        self, gate_up, states, token_ids, offsets, source_lora
    )
    y = matmul(activated, self.down_proj, offs=offsets)
    y = y + self.down_proj_bias.index_select(0, expert_ids)
    if down_delta is not None:
        y = y + down_delta
    scores = routing_weights.gather(1, choices).flatten()
    y = (y * scores[permutation, None]).to(states.dtype)
    by_token = (
        torch.empty_like(y)
        .index_copy_(0, permutation, y)
        .view(-1, top_k, self.hidden_size)
    )
    result = by_token[:, 0]
    for slot in range(1, top_k):
        result = result + by_token[:, slot]
    return result.reshape_as(hidden_states)


def grouped_forward(
    self: DenseExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    source_lora: Tensor | None = None,
) -> Tensor:
    return _dense_forward(
        self, hidden_states, router_indices, routing_weights, F.grouped_mm, source_lora
    )


def eager_forward(
    self: DenseExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
    source_lora: Tensor | None = None,
) -> Tensor:
    from loom.kernels.moe.grouped_linear import split_mm

    return _dense_forward(
        self, hidden_states, router_indices, routing_weights, split_mm, source_lora
    )


def cute_forward(
    self: DenseExperts | PackedExperts,
    hidden_states: Tensor,
    router_indices: Tensor,
    routing_weights: Tensor,
) -> Tensor:
    plan: MoEPlan = getattr(self, "moe_plan")
    adapter = getattr(self, "expert_lora", None)
    factors, slots = (
        adapter.routed_factors(router_indices, plan.group)
        if adapter is not None
        else (None, None)
    )
    # HF returns the scores in top-k order. Keep each score paired with
    # its expert when sorting assignments for ordered BF16 accumulation.
    router_indices, choices = router_indices.sort(dim=1)
    active_scores = routing_weights.gather(1, choices)
    gate_up, down = (
        self.native_projections()
        if isinstance(self, PackedExperts)
        else (self.gate_up_proj.mT, self.down_proj.mT)
    )
    with torch.autocast(hidden_states.device.type, enabled=False):
        out = run_moe(
            plan,
            hidden_states.reshape(-1, self.hidden_size),
            router_indices,
            active_scores,
            gate_up,
            down,
            gate_up_bias=self.gate_up_proj_bias,
            down_bias=self.down_proj_bias,
            lora=factors,
            adapter_slots=slots,
        )
    return out.reshape_as(hidden_states)


def configure_experts(
    backbone: Backbone, backend: str, *, compute: DType = DType.BF16
) -> None:
    banks = [layer.mlp.experts for layer in backbone.layers]
    plan: MoEPlan | None = getattr(banks[0], "moe_plan", None)
    if plan is not None and plan.uses_peer:
        raise ValueError("close the peer workspace before changing expert kernels")
    # Validate every layer before replacing any kernel on a live model.
    forward = None
    label = "triton_decode_bf16_grouped_mm"
    if compute in (DType.MXFP4, DType.NVFP4, DType.MXFP8) or (
        compute == DType.BF16
        and backend == "cute"
        and isinstance(banks[0], PackedExperts)
    ):
        if backend != "cute" or not all(
            isinstance(bank, PackedExperts) for bank in banks
        ):
            raise ValueError(
                "native block-scaled compute needs the CuTe backend and packed checkpoint weights"
            )
        for bank in banks:
            if (
                not bank.down_proj.is_cuda
                or torch.cuda.get_device_capability(bank.down_proj.device)[0] != 10
            ):
                raise ValueError("packed CuTe experts require Blackwell SM100/SM103")
            if (bank.alpha, bank.limit) != (1.702, 7):
                raise ValueError("CuTe clipped SwiGLU requires alpha=1.702 and limit=7")
        forward = cute_forward
        label = (
            "cute_transient_bf16_grouped_mm"
            if compute == DType.BF16
            else "cute_blockscaled_grouped_mm"
        )
    elif compute != DType.BF16:
        raise ValueError(f"unsupported expert compute dtype {compute}")
    elif backend in {"fused", "fused-tiles"}:
        if not all(isinstance(bank, PackedExperts) for bank in banks):
            raise ValueError(
                "fused GPT-OSS experts require resident packed MXFP4 weights"
            )
        from loom.kernels.moe.mxfp4_mlp import fused_forward, tile_fused_forward

        if backend == "fused":
            forward, label = fused_forward, "mxfp4_transient_bf16_grouped_mm_fused"
        else:
            forward, label = tile_fused_forward, "triton_packed_grouped_bf16_fused"
    elif backend in {"grouped", "cute"}:
        if backend == "grouped" and any(
            p.requires_grad for bank in banks for p in bank.parameters(recurse=False)
        ):
            raise ValueError(
                "grouped GPT-OSS experts require frozen expert weights (LoRA)"
            )
        for bank in banks:
            for name in ("gate_up_proj", "down_proj"):
                weight = getattr(bank, name, None)
                if (
                    isinstance(bank, PackedExperts)
                    or not isinstance(weight, Tensor)
                    or not weight.is_cuda
                    or weight.dtype != torch.bfloat16
                ):
                    raise ValueError(
                        f"{backend} GPT-OSS experts require resident BF16 CUDA weights"
                    )
            if backend == "cute":
                if torch.cuda.get_device_capability(bank.gate_up_proj.device)[0] != 10:
                    raise ValueError(
                        "CuTe GPT-OSS experts require a Blackwell SM100/SM103 GPU"
                    )
                if (bank.alpha, bank.limit) != (1.702, 7):
                    raise ValueError(
                        "CuTe GPT-OSS activation requires alpha=1.702 and limit=7"
                    )
        if backend == "grouped" and not callable(getattr(F, "grouped_mm", None)):
            raise ValueError(
                "grouped GPT-OSS experts require torch.nn.functional.grouped_mm"
            )
        forward = cute_forward if backend == "cute" else grouped_forward
    elif backend != "eager":
        raise ValueError(
            "GPT-OSS experts must be eager, grouped, cute, fused or fused-tiles"
        )
    for bank in banks:
        if isinstance(bank, PackedExperts):
            if bank.forward_dtype != compute:
                bank.clear_native_operands()
            bank.forward_dtype = compute
            bank.projection_backend = label
        if forward is not None:
            bank.forward = MethodType(forward, bank)
        elif not isinstance(bank, PackedExperts) and (
            hasattr(bank, "expert_lora")
            or getattr(bank, "save_preactivation", None) is not None
        ):
            bank.forward = MethodType(eager_forward, bank)
        else:
            bank.__dict__.pop("forward", None)
    _configure_routing(backbone)
