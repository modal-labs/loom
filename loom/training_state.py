"""Model, optimizer and update count for torch.distributed.checkpoint (DCP)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.tensor import DeviceMesh, DTensor, Shard
from torch.optim import AdamW, Optimizer

if TYPE_CHECKING:
    from .kernels.rounding_rng import SeedGenerator


@dataclass
class TrainingState:
    """Pass {"train": TrainingState(...)} to DCP save/load on every rank.

    To resume an older mixed-adapter AdamW checkpoint with absent moment keys,
    load into a fresh optimizer with DefaultLoadPlanner(allow_partial_load=True).
    """

    model: nn.Module
    optimizer: Optimizer
    step: int = 0
    rounding_rng: SeedGenerator | None = None

    def __post_init__(self) -> None:
        if self.rounding_rng is None:
            model = (
                self.model.module
                if isinstance(self.model, nn.parallel.DistributedDataParallel)
                else self.model
            )
            self.rounding_rng = getattr(model, "rounding_rng", None)

    def _preserve_lazy_adamw(self) -> bool:
        return type(self.optimizer) is AdamW and (
            getattr(self.model, "expert_parallel", None) is not None
            or any(getattr(m, "num_adapters", 1) > 1 for m in self.model.modules())
        )

    def _adamw_template(self, *, moments: bool) -> AdamW:
        # DCP calls state_dict() both to save and to allocate the destination of
        # a load. It otherwise runs a dummy optimizer step on a fresh AdamW.
        shadow = AdamW([dict(group) for group in self.optimizer.param_groups])
        sharded = bool(FullyShardedDataParallel.fsdp_modules(self.model))
        for group in shadow.param_groups:
            dtype = (
                torch.float64
                if not group["fused"] and torch.get_default_dtype() == torch.float64
                else torch.float32
            )
            for param in group["params"]:
                existing = self.optimizer.state.get(param)
                if existing:
                    shadow.state[param] = existing.copy()
                    continue
                if not param.requires_grad:
                    continue
                entry = shadow.state[param]
                if not moments:
                    continue

                # Plain parameters stage on the CPU. Distributed tensors retain
                # their layout and device for DCP resharding.
                device = (
                    "cpu"
                    if type(param) is nn.Parameter and not sharded
                    else param.device
                )
                step_device = device if group["capturable"] or group["fused"] else "cpu"
                # A negative step identifies a never-trained slot. All moment
                # destinations must be distinct: DCP may fill them with live data.
                entry["step"] = torch.full((), -1, dtype=dtype, device=step_device)
                entry["exp_avg"] = torch.zeros_like(param, device=device)
                entry["exp_avg_sq"] = torch.zeros_like(param, device=device)
                if group["amsgrad"]:
                    entry["max_exp_avg_sq"] = torch.zeros_like(param, device=device)
        return shadow

    def _expert_views(
        self, model: dict, optimizer: dict, *, loading: bool
    ) -> tuple[dict, dict]:
        """Describe local expert ownership to DCP, or recover ordinary local tensors."""
        ep = getattr(self.model, "expert_parallel", None)
        if ep is None:
            return model, optimizer
        shards = set(self.model.expert_sharded_parameters())
        shards.update(self.model.expert_sharded_buffers())
        meshes: dict[str, DeviceMesh] = {}

        def view(value: torch.Tensor, *, scalar: bool = False) -> torch.Tensor:
            if loading:
                local = value.to_local()
                return local.reshape(()) if scalar else local
            # Dormant AdamW slots stage on CPU even for a CUDA model. Building
            # metadata around each tensor on its own device avoids copying them.
            device = value.device.type
            if device not in meshes:
                meshes[device] = DeviceMesh.from_group(ep.group, device)
            # Each owner can have its own lazy AdamW counter. A scalar step
            # would otherwise be deduplicated by DCP as replicated state.
            local = value.reshape(1) if scalar else value
            return DTensor.from_local(local, meshes[device], [Shard(0)])

        weights = model.copy()
        moments = optimizer["state"].copy()
        for name, value in chain(
            self.model.named_parameters(), self.model.named_buffers()
        ):
            if value not in shards:
                continue
            weights[name] = view(model[name])
            if name in moments:
                moments[name] = {
                    key: view(moment, scalar=key == "step")
                    if isinstance(moment, torch.Tensor)
                    else moment
                    for key, moment in moments[name].items()
                }
        return weights, {**optimizer, "state": moments}

    def state_dict(self) -> dict:
        # DCP canonicalizes parameter names across plain modules and DDP wrappers.
        opt = (
            self._adamw_template(moments=True)
            if self._preserve_lazy_adamw()
            else self.optimizer
        )
        model_state, optimizer_state = get_state_dict(self.model, opt)
        model_state, optimizer_state = self._expert_views(
            model_state, optimizer_state, loading=False
        )
        state = {"model": model_state, "optimizer": optimizer_state, "step": self.step}
        if self.rounding_rng is not None:
            # Ragged EP ranks can consume different numbers of random blocks.
            # Save each rank's cursor under a distinct DCP key.
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            state["rounding_rng"] = {
                "world_size": world,
                str(rank): self.rounding_rng.state_dict(),
            }
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        model_state, saved = self._expert_views(
            state_dict["model"], state_dict["optimizer"], loading=True
        )
        if self._preserve_lazy_adamw():
            set_model_state_dict(self.model, model_state)
            opt = self._adamw_template(moments=False)
            # Drop dormant placeholders before AdamW moves restored moments to
            # the parameter's device. Only active adapters need GPU memory.
            active = {
                key: entry
                for key, entry in saved["state"].items()
                if entry["step"].item() != -1
            }
            set_optimizer_state_dict(
                self.model,
                opt,
                {**saved, "state": active},
                options=StateDictOptions(strict=False),
            )
            self.optimizer.load_state_dict(opt.state_dict())
        else:
            set_state_dict(
                self.model,
                self.optimizer,
                model_state_dict=model_state,
                optim_state_dict=saved,
            )
        self.step = state_dict["step"]
        if self.rounding_rng is not None and "rounding_rng" in state_dict:
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            rngs = state_dict["rounding_rng"]
            if rngs["world_size"] != world:
                raise ValueError(
                    "restoring per-rank rounding cursors requires the saved world size"
                )
            self.rounding_rng.load_state_dict(rngs[str(rank)])
