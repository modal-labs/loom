"""Optimizer settings and construction for Loom training."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..numerics import DType
from ..parallelism import Parallelism
from .sharding import OptimizerShard

if TYPE_CHECKING:
    from .muon import MuonAdamW


@dataclass(frozen=True)
class _Setup:
    lr: float
    groups: list[dict]
    owners: set[nn.Parameter]
    shards: dict[Tensor, OptimizerShard] | None
    cuda: bool
    offload: float


class OptimizerConfig(ABC):
    """Settings for building a live optimizer from a model and learning rate."""

    name: ClassVar[str]

    @abstractmethod
    def supports_lora(self) -> bool:
        """Whether this configuration can train LoRA adapters."""

    def build(
        self,
        model: nn.Module,
        lr: float,
        *,
        device: torch.device | None = None,
        broadcast_buffers: bool = True,
        parallelism: Parallelism | None = None,
        offload_optimizer_state: float = 0.0,
    ) -> torch.optim.Optimizer:
        """Set up sharding and replicas, then build the optimizer for this model."""
        from ..fsdp import local_parameters, shard_model
        from ..parallelism import expert_shards
        from ..parameter_policy import compressed_gradients
        from .accumulation import configure_gradient_accumulation, full_fine_tuning
        from .sharding import optimizer_shards

        offload = validate_offload_fraction(offload_optimizer_state)
        full = full_fine_tuning(model)
        if not full and not self.supports_lora():
            raise ValueError(
                f"{self.name} requires full fine-tuning (lora_rank=0) with these settings"
            )
        configured = getattr(model, "loom_parallelism", None)
        layout = (
            parallelism
            or configured
            or getattr(model, "_fsdp_wire_layout", Parallelism())
        )
        if layout != getattr(model, "_fsdp_wire_layout", layout):
            raise ValueError("optimizer parallelism differs from the FSDP wire layout")
        if configured is not None and layout != configured:
            raise ValueError("optimizer parallelism differs from the model's FSDP mesh")
        if full and layout.fsdp == 1:
            configure_gradient_accumulation(model)
        if layout.fsdp > 1:
            if configured is None:
                shard_model(model, layout, defer_replica_sync=full)
        elif (
            dist.is_initialized()
            and dist.get_world_size() > 1
            and getattr(model, "expert_parallel", None) is None
        ):
            _register_replicas(model, broadcast_buffers)
        # Fused AdamW cannot mix DTensors and ordinary tensors in one call.
        # Keep full fine-tuning groups stable across changes to FSDP and EP.
        local = local_parameters(model, layout)
        owners = (
            expert_shards(model)
            if getattr(model, "expert_parallel", None) is not None
            or (full and hasattr(model, "expert_sharded_parameters"))
            else set()
        )
        params = [p for p in model.parameters() if p.requires_grad]
        groups = [
            {"params": group}
            for group in (
                [p for p in params if p not in owners and p not in local],
                [p for p in params if p in owners],
                [p for p in params if p not in owners and p in local],
            )
            if group
        ]
        cuda = (
            device.type == "cuda"
            if device is not None
            else any(p.is_cuda for p in params)
        )
        shards = None
        block_shapes = {}
        if full:
            if getattr(model, "mxfp8_training", False):
                from ..block_scaled_tensor import MXFP8Parameter
                from ..models.mxfp8 import training_weights

                block_shapes = {
                    p: MXFP8Parameter.tile_shape for p in training_weights(model)
                }
            shards = optimizer_shards(
                model,
                params,
                owners,
                compressed_gradients(model),
                block_shapes=block_shapes,
            )
        setup = _Setup(lr, groups, owners, shards, cuda, offload if cuda else 0.0)
        optimizer = self._build(model, setup)
        if block_shapes:
            from ..models.mxfp8 import pack_training_weights
            from .adam import AdamW

            if not isinstance(optimizer, AdamW):
                raise TypeError(
                    "Packed MXFP8 training requires Loom AdamW or MuonAdamW"
                )
            pack_training_weights(model, block_shapes, optimizer)
        return optimizer

    @abstractmethod
    def _build(self, model: nn.Module, setup: _Setup) -> torch.optim.Optimizer:
        """Select the update rule for each prepared parameter group."""


@dataclass(frozen=True, kw_only=True)
class AdamWConfig(OptimizerConfig):
    """AdamW with FP32 updates and optional stochastically rounded BF16 moments."""

    name = "AdamW"
    moment_dtype: DType = DType.FP32

    def __post_init__(self) -> None:
        object.__setattr__(self, "moment_dtype", DType(self.moment_dtype))
        if self.moment_dtype not in (DType.FP32, DType.BF16):
            raise ValueError("AdamW moments must be fp32 or bf16")

    def supports_lora(self) -> bool:
        return self.moment_dtype == DType.FP32

    def _build(self, model: nn.Module, setup: _Setup) -> torch.optim.AdamW:
        from .adam import AdamW

        if (
            setup.shards is None
            and not setup.offload
            and not any(
                AdamW.needs_master(p) for g in setup.groups for p in g["params"]
            )
        ):
            return torch.optim.AdamW(
                setup.groups, lr=setup.lr, fused=setup.cuda, foreach=False
            )
        ep = getattr(model, "expert_parallel", None)
        offsets: dict[Tensor, int] | None = None
        if ep is not None and self.moment_dtype == DType.BF16:
            offsets = {p: ep.group.rank() * p.numel() for p in setup.owners}
        return AdamW(
            setup.groups,
            lr=setup.lr,
            fused=setup.cuda,
            foreach=False,
            moment_dtype=self.moment_dtype,
            expert_offsets=offsets,
            offload_optimizer_state=setup.offload,
            shards=setup.shards,
        )


@dataclass(frozen=True, kw_only=True)
class MuonAdamWConfig(OptimizerConfig):
    """RMS-matched Muon for hidden matrices and AdamW for all other weights.

    Full fine-tuning only. Both updates use one learning rate and FP32 state.
    """

    name = "MuonAdamW"

    def supports_lora(self) -> bool:
        return False

    def _build(self, model: nn.Module, setup: _Setup) -> MuonAdamW:
        from .muon import MuonAdamW, muon_groups

        return MuonAdamW(
            muon_groups(model, setup.groups),
            lr=setup.lr,
            fused=setup.cuda,
            offload_optimizer_state=setup.offload,
            shards=setup.shards,
        )


def validate_offload_fraction(value: float) -> float:
    """Validate the target fraction of optimizer state to offload.

    Loom rounds the byte budget up to whole parameters and keeps their
    state in pinned host memory between updates.
    """
    message = "offload_optimizer_state must be a fraction between 0 and 1"
    if not isinstance(value, (int, float)):
        raise TypeError(message)
    if not 0 <= value <= 1:
        raise ValueError(message)
    return float(value)


def _register_replicas(model: nn.Module, broadcast_buffers: bool) -> None:
    """Start every replica from rank 0's weights and reduce over the world."""
    from torch.distributed.utils import (
        _sync_module_states,
        _verify_param_shape_across_processes,
    )

    from ..block_scaled_tensor import broadcast_block_scaled

    group = dist.group.WORLD
    assert group is not None
    skipped = broadcast_block_scaled(model)
    trainable: list[Tensor] = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and name not in skipped
    ]
    if trainable:
        _verify_param_shape_across_processes(group, trainable)
    _sync_module_states(model, group, 250 * 1024 * 1024, 0, skipped, broadcast_buffers)
    setattr(model, "loom_replicas", True)
