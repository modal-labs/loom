"""In-place LoRA lifecycle between optimizer steps."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import replace
from math import sqrt

import torch
import torch.distributed as dist
from torch import nn

from .layers.expert_lora import ExpertLoRA
from .layers.linear import LoRALinear, _LinearFactors
from .layers.lora_config import LoRAConfig
from .models.base import Model


def agree_on_adapter(
    device: torch.device, request: object | None, operation: str
) -> None:
    """All ranks must finish preparation and agree before gathering or committing.

    A rank that failed preparation votes with None and keeps its own exception.
    """
    digest = (
        hashlib.sha256(repr((operation, request)).encode()).digest()
        if request is not None
        else bytes(32)
    )
    vote = torch.tensor(list(digest), dtype=torch.uint8, device=device)
    votes = vote.new_empty((dist.get_world_size() * vote.numel(),))
    dist.all_gather_into_tensor(votes, vote)
    if request is not None and (votes.view(-1, vote.numel()) != vote).any().item():
        raise RuntimeError(
            f"Inconsistent adapter {operation} request or preparation failed on another rank"
        )


def _layers(
    model: Model,
) -> Iterator[tuple[str, str | None, LoRALinear | ExpertLoRA]]:
    for layer in model.modules():
        if isinstance(layer, LoRALinear):
            if layer.lora_target is None:
                raise ValueError("Dynamic LoRA projections must declare their target")
            yield layer.lora_target, layer.projection, layer
        expert = getattr(layer, "expert_lora", None)
        if isinstance(expert, ExpertLoRA):
            yield "train_mlp", None, expert


def _resolve(model: Model, config: LoRAConfig | None) -> LoRAConfig | None:
    """Record the projections actually selected by an implicit per-slot request."""
    maximum = model.max_lora_config
    if (
        config is not None
        and config.train_attn
        and config.attn_targets is None
        and maximum is not None
        and maximum.attn_targets is not None
    ):
        return replace(config, attn_targets=maximum.attn_targets)
    return config


def _validate(
    configs: tuple[LoRAConfig | None, ...],
    layers: Sequence[tuple[str, str | None, object]],
) -> None:
    available = {target for target, _, _ in layers}
    attention = {name for target, name, _ in layers if target == "train_attn" and name}
    for config in configs:
        if config is not None:
            config.validate_targets(available, attention)


def set_adapter_layout(model: Model, configs: tuple[LoRAConfig | None, ...]) -> None:
    """Restore logical ranks without touching parameters or optimizer state."""
    if model.max_lora_rank is None or len(configs) != model.num_adapters:
        raise ValueError("Adapter layout does not match the reserved capacity")
    if any(c is not None and c.rank > model.max_lora_rank for c in configs):
        raise ValueError("Adapter rank exceeds max_lora_rank")
    layers = list(_layers(model))
    _validate(configs, layers)
    if model.max_lora_config is None:
        # Custom models can attach their own adapters and set only max_lora_rank.
        model.max_lora_config = LoRAConfig(model.max_lora_rank)
    for target, name, layer in layers:
        for slot, config in enumerate(configs):
            layer.adapter_for_slot(slot).rank = (
                config.rank_for(target, name) if config is not None else 0
            )
    model.lora_adapters = tuple(_resolve(model, c) for c in configs)


def _parameters(factors: _LinearFactors | ExpertLoRA) -> Iterator[torch.Tensor]:
    # Slot zero owns the other slots as children. Never recurse into those.
    if isinstance(factors, ExpertLoRA):
        yield from factors.parameters(recurse=False)
    else:
        yield factors.lora_A.weight
        yield factors.lora_B.weight


def _banks(model: nn.Module, size: int) -> Iterator[LoRALinear | ExpertLoRA]:
    # Extra expert slots are ExpertLoRA modules. Only the parent owns all slots.
    for bank in model.modules():
        if isinstance(bank, (LoRALinear, ExpertLoRA)) and bank.num_adapters == size:
            yield bank


def scaled_factors(model: nn.Module) -> dict[torch.Tensor, float]:
    """Each B leaf of an adapter with alpha != rank, and the alpha / rank it stores."""
    configs = getattr(model, "lora_adapters", ())
    scales = {
        slot: config.scale
        for slot, config in enumerate(configs)
        if config is not None and config.scale != 1
    }
    if not scales:
        return {}
    scaled: dict[torch.Tensor, float] = {}
    for layer in _banks(model, len(configs)):
        for slot, scale in scales.items():
            factors = layer.adapter_for_slot(slot)
            if isinstance(factors, ExpertLoRA):
                if factors.gated:
                    scaled[factors.gate_B] = scale
                scaled[factors.up_B] = scale
                scaled[factors.down_B] = scale
            else:
                scaled[factors.lora_B.weight] = scale
    return scaled


def parameters_by_slot(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> list[list[nn.Parameter]]:
    """Partition optimizer leaves once, after EP and FSDP have replaced parameters."""
    params = [p for group in optimizer.param_groups for p in group["params"]]
    num_adapters = getattr(model, "num_adapters", 0)
    if num_adapters < 2:
        return [params]
    owners = {
        p: slot
        for layer in _banks(model, num_adapters)
        for slot in range(num_adapters)
        for p in _parameters(layer.adapter_for_slot(slot))
    }
    slots: list[list[nn.Parameter]] = [[] for _ in range(num_adapters)]
    for p in params:
        if p not in owners:
            if not p.requires_grad and p.grad is None:
                continue
            raise ValueError("Multi-adapter training requires a frozen base")
        slots[owners[p]].append(p)
    return slots


class AdapterSlot:
    """A view of one preallocated index across all model projections."""

    def __init__(self, model: nn.Module, slot: int) -> None:
        if not isinstance(model, Model) or model.max_lora_rank is None:
            raise ValueError(
                "Reserve dynamic adapters with max_lora_rank or max_lora_config when building the model"
            )
        if type(slot) is not int or not 0 <= slot < model.num_adapters:
            raise ValueError(f"adapter_slot must be in [0, {model.num_adapters})")
        self.model = model
        self.slot = slot
        self.capacity = model.max_lora_rank
        self.factors = [
            (target, name, layer.adapter_for_slot(slot))
            for target, name, layer in _layers(model)
        ]

    @property
    def config(self) -> LoRAConfig | None:
        return self.model.lora_adapters[self.slot]

    def validate(self, config: LoRAConfig) -> None:
        if not isinstance(config, LoRAConfig) or config.rank > self.capacity:
            raise ValueError(
                f"Expected a LoRAConfig with rank <= max_lora_rank ({self.capacity})"
            )
        _validate((config,), self.factors)

    @torch.no_grad()
    def reset(
        self, config: LoRAConfig | None, optimizer: torch.optim.Optimizer | None
    ) -> None:
        """Forget this index's weights and training history, preserving all leaf identities."""
        for target, name, factors in self.factors:
            for param in _parameters(factors):
                param.grad = None
                if optimizer is not None:
                    optimizer.state.pop(param, None)
                param.zero_()
            factors.rank = config.rank_for(target, name) if config is not None else 0
        configs = list(self.model.lora_adapters)
        configs[self.slot] = _resolve(self.model, config)
        self.model.lora_adapters = tuple(configs)

    @torch.no_grad()
    def initialize(
        self, config: LoRAConfig, optimizer: torch.optim.Optimizer, *, seed: int
    ) -> None:
        self.validate(config)
        if self.config is not None:
            raise ValueError(f"Adapter slot {self.slot} is occupied")
        device = next(self.model.parameters()).device
        generator = torch.Generator(device=device).manual_seed(seed)
        self.reset(config, optimizer)
        ep = getattr(self.model, "expert_parallel", None)

        def initialize_a(weight: torch.Tensor) -> None:
            bound = 1 / sqrt(weight.size(-1))
            weight.uniform_(-bound, bound, generator=generator)

        for _, _, factors in self.factors:
            rank = factors.rank
            if not rank:
                continue
            if isinstance(factors, ExpertLoRA):
                if factors.gated:
                    initialize_a(factors.gate_A[:rank])
                initialize_a(factors.up_A[:rank])
                down = factors.down_A[:, :rank]
                if ep is None:
                    initialize_a(down)
                else:
                    # Draw in global expert order so initialization is invariant to EP.
                    full = down.new_empty(
                        (ep.group.size() * len(down), *down.shape[1:])
                    )
                    initialize_a(full)
                    down.copy_(full.chunk(ep.group.size())[ep.group.rank()])
            else:
                initialize_a(factors.lora_A.weight[:rank])
