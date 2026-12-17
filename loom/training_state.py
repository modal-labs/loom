"""Model, optimizer and update count for torch.distributed.checkpoint (DCP)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.tensor import DeviceMesh, DTensor, Shard
from torch.optim import Adam, AdamW

from .block_scaled_tensor import _checkpoint_parts
from .host_memory import host_writer
from .layers.lora_config import LoRAConfig
from .models.base import Model
from .optimizer.adam import MasterAdamW, adam_state, fresh_optimizer
from .parallelism import expert_shards

if TYPE_CHECKING:
    from .kernels.rounding_rng import SeedGenerator


@dataclass
class TrainingState:
    """Pass {"train": TrainingState(...)} to DCP save/load on every rank.

    Supports PyTorch Adam, AdamW and Loom's FP32 master variant. To resume an
    older mixed-adapter checkpoint with absent moment keys,
    load into a fresh optimizer with DefaultLoadPlanner(allow_partial_load=True).
    """

    model: nn.Module
    optimizer: Adam
    step: int = 0
    rounding_rng: SeedGenerator | None = None
    fsdp_rounding_rng: SeedGenerator | None = None

    def __post_init__(self) -> None:
        # Subclasses can use additional per-parameter state. Never let DCP
        # discover an unknown schema by stepping the live optimizer.
        if type(self.optimizer) not in (Adam, AdamW, MasterAdamW):
            raise TypeError(
                "TrainingState supports torch.optim.Adam, AdamW and Loom MasterAdamW "
                f"only, got {type(self.optimizer).__qualname__}"
            )
        model = self.model
        if self.rounding_rng is None:
            self.rounding_rng = getattr(model, "rounding_rng", None)
        if self.fsdp_rounding_rng is None:
            self.fsdp_rounding_rng = getattr(model, "fsdp_rounding_rng", None)

    def _rounding_generators(self) -> Iterator[tuple[str, SeedGenerator]]:
        if self.rounding_rng is not None:
            yield "rounding_rng", self.rounding_rng
        if self.fsdp_rounding_rng is not None:
            yield "fsdp_rounding_rng", self.fsdp_rounding_rng

    def _adam_template(self, *, moments: bool) -> Adam:
        # DCP calls state_dict() both to save and to allocate the destination of
        # a load. It otherwise runs a dummy step on a fresh optimizer.
        if moments and isinstance(self.optimizer, MasterAdamW):
            # DCP reads pinned moments directly, outside the CUDA streams.
            self.optimizer.synchronize_offload()
        shadow = fresh_optimizer(self.optimizer)
        offload = isinstance(shadow, MasterAdamW) and shadow.offload_optimizer_state
        sharded = bool(FullyShardedDataParallel.fsdp_modules(self.model))
        for group in shadow.param_groups:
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
                entry.update(
                    adam_state(
                        param,
                        group,
                        master=isinstance(shadow, MasterAdamW),
                        staging=device,
                        offload_optimizer_state=offload,
                        offload_master_weights=offload
                        and shadow.offload_master_weights,
                        bf16_moments=getattr(shadow, "bf16_moments", False),
                    )
                )
        return shadow

    def _expert_views(
        self, model: dict, optimizer: dict, *, loading: bool
    ) -> tuple[dict, dict]:
        """Map between DCP's global expert order and the rank's EP-local weights."""
        ep = getattr(self.model, "expert_parallel", None)
        if ep is None:
            return model, optimizer
        shards = expert_shards(self.model)

        @cache
        def mesh(device: str, inner: DeviceMesh | None = None) -> DeviceMesh:
            if inner is None:
                return DeviceMesh.from_group(ep.group, device)
            # EP owns contiguous expert intervals. Within each interval E-FSDP
            # can shard the expert axis again, or shard a projection dimension.
            # Prepend EP so DCP computes global offsets in checkpoint order.
            assert inner.mesh_dim_names is not None
            ranks = torch.arange(dist.get_world_size(), device="cpu")
            return DeviceMesh.from_group(
                [ep.group, *inner.get_all_groups()],
                device,
                ranks.view(*inner.shape, ep.group.size()).movedim(-1, 0),
                mesh_dim_names=("ep", *inner.mesh_dim_names),
            )

        def view(
            value: torch.Tensor, owner: torch.Tensor, *, scalar: bool = False
        ) -> torch.Tensor:
            if loading:
                assert isinstance(value, DTensor)
                local = value.to_local()
                if isinstance(owner, DTensor) and not scalar:
                    # from_local moves data to the mesh device. Reuse the
                    # owner's layout for CPU moments without a GPU copy.
                    if local.device.type != owner.device_mesh.device_type:
                        spec = owner._spec
                        assert spec.tensor_meta is not None
                        meta = spec.tensor_meta._replace(dtype=local.dtype)
                        return DTensor(
                            local,
                            spec.shallow_copy_with_tensor_meta(meta),
                            requires_grad=False,
                        )
                    return DTensor.from_local(
                        local,
                        owner.device_mesh,
                        owner.placements,
                        shape=owner.shape,
                        stride=owner.stride(),
                    )
                return local.reshape(()) if scalar else local
            # Dormant slots stage on CPU even for a CUDA model. Building
            # metadata around each tensor on its own device avoids copying them.
            device = value.device.type
            if isinstance(value, DTensor):
                return DTensor.from_local(
                    value.to_local(),
                    mesh(device, value.device_mesh),
                    (Shard(0), *value.placements),
                    shape=torch.Size(
                        (ep.group.size() * value.size(0), *value.shape[1:])
                    ),
                    stride=value.stride(),
                )
            # Each owner can have its own lazy Adam counter. A scalar step
            # would otherwise be deduplicated by DCP as replicated state.
            local = value.reshape(1) if scalar else value
            return DTensor.from_local(local, mesh(device), [Shard(0)])

        weights = model.copy()
        moments = optimizer["state"].copy()
        for name, value in self.model.named_parameters():
            if value not in shards:
                continue
            # A frozen packed parameter contributes separate physical keys.
            # Each part has its own shape and can have different placements.
            if parts := _checkpoint_parts(value):
                for suffix, owner in parts.items():
                    key = name + suffix
                    weights[key] = view(model[key], owner)
                continue
            weights[name] = view(model[name], value)
            if name in moments:
                moments[name] = {
                    key: view(moment, value, scalar=key == "step")
                    if isinstance(moment, torch.Tensor)
                    else moment
                    for key, moment in moments[name].items()
                }
        return weights, {**optimizer, "state": moments}

    def _shared_readers(self) -> Iterator[tuple[str, torch.Tensor]]:
        model = self.model
        for name in getattr(model, "host_parameter_names", ()):
            weight = model.get_parameter(name)
            if not host_writer(weight):
                yield name, weight.detach()

    def state_dict(self) -> dict:
        # Keep the same schema when DCP reshards between plain and FSDP models,
        # even before the first update or when a rank has unused parameters.
        opt = self._adam_template(moments=True)
        model_state, optimizer_state = get_state_dict(self.model, opt)
        model_state, optimizer_state = self._expert_views(
            model_state, optimizer_state, loading=False
        )
        # Only the writer requests shared storage from DCP on load.
        for name, _ in self._shared_readers():
            del model_state[name]
        state = {"model": model_state, "optimizer": optimizer_state, "step": self.step}
        model = self.model
        if isinstance(model, Model) and model.max_lora_rank is not None:
            # One DCP leaf keeps the schema independent of which slots are vacant.
            state["adapter_layout"] = json.dumps(
                {"max_lora_rank": model.max_lora_rank, "configs": model.lora_adapters},
                default=asdict,
            )
        for name, generator in self._rounding_generators():
            # Expert computation and gradient reduction consume draws independently.
            # Keep each stream's cursor under a distinct DCP key on each rank.
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            state[name] = {"world_size": world, str(rank): generator.state_dict()}
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        model = self.model
        if isinstance(model, Model) and model.max_lora_rank is not None:
            from .adapters import set_adapter_layout

            if "adapter_layout" not in state_dict:
                raise ValueError("checkpoint is missing the dynamic adapter layout")
            layout = json.loads(state_dict["adapter_layout"])
            if layout["max_lora_rank"] != model.max_lora_rank:
                raise ValueError("checkpoint adapter capacity differs from model")
            configs = tuple(
                LoRAConfig(**c) if c is not None else None for c in layout["configs"]
            )
            # Check count and all logical ranks before changing any layer.
            set_adapter_layout(model, configs)
        elif "adapter_layout" in state_dict:
            raise ValueError("checkpoint requires a dynamic adapter model")

        model_state, saved = self._expert_views(
            state_dict["model"], state_dict["optimizer"], loading=True
        )
        # DCP finished the writer's reads before handing us the state dict.
        model_state.update(self._shared_readers())
        set_model_state_dict(self.model, model_state)
        opt = self._adam_template(moments=False)
        # Drop dormant placeholders before Adam installs the restored tensors.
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
        self.step = state_dict["step"]
        for name, generator in self._rounding_generators():
            if name not in state_dict:
                continue
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            rngs = state_dict[name]
            if rngs["world_size"] != world:
                raise ValueError(
                    "restoring per-rank rounding cursors requires the saved world size"
                )
            generator.load_state_dict(rngs[str(rank)])
        # Restoring frozen expert weights invalidates the prepared operands
        # referenced by captured kernels. Discover them again on the next step.
        if (graphs := getattr(model, "_moe_graphs", None)) is not None:
            graphs.close()
