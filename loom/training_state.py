"""Model, optimizer and update count for torch.distributed.checkpoint (DCP)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache

import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.tensor import DeviceMesh, DTensor, Shard
from torch.optim import Adam, AdamW

from .block_scaled_tensor import MXFP8Parameter, _checkpoint_parts
from .host_memory import host_writer
from .layers.lora_config import LoRAConfig
from .models.base import Model
from .numerics import DType
from .optimizer.accumulation import full_fine_tuning
from .optimizer.adam import MasterAdamW, adam_state, fresh_optimizer
from .optimizer.sharding import OptimizerShard, buckets, gather_weights, local
from .parallelism import expert_shards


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

    def __post_init__(self) -> None:
        # Subclasses can use additional per-parameter state. Never let DCP
        # discover an unknown schema by stepping the live optimizer.
        if type(self.optimizer) not in (Adam, AdamW, MasterAdamW):
            raise TypeError(
                "TrainingState supports torch.optim.Adam, AdamW and Loom MasterAdamW "
                f"only, got {type(self.optimizer).__qualname__}"
            )

    def _adam_template(self, *, moments: bool) -> Adam:
        # DCP calls state_dict() both to save and to allocate the destination of
        # a load. It otherwise runs a dummy step on a fresh optimizer.
        if moments and isinstance(self.optimizer, MasterAdamW):
            # DCP reads pinned state directly, outside the CUDA streams.
            self.optimizer.synchronize_offload()
        shadow = fresh_optimizer(self.optimizer)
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

                # Preserve the optimizer's sharding on load, including when
                # the destination for every FP32 state tensor is on the host.
                offload = isinstance(shadow, MasterAdamW) and param in shadow.offloaded
                master = isinstance(shadow, MasterAdamW) and shadow.needs_master(param)
                host_master = offload and shadow.offload_master
                initial = None
                if isinstance(shadow, MasterAdamW):
                    initial = shadow.initial_masters.get(param)
                    param = shadow.state_parameter(param)
                device = (
                    "cpu"
                    if host_master or (type(param) is nn.Parameter and not sharded)
                    else param.device
                )
                entry.update(
                    adam_state(
                        param,
                        group,
                        master=master,
                        initial_master=initial,
                        staging=device,
                        offload_optimizer_state=offload,
                        moment_dtype=shadow.moment_dtype
                        if isinstance(shadow, MasterAdamW)
                        else DType.FP32,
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
        # Full fine-tuning synchronizes activity across all ranks, so its
        # scalar Adam step is independent of the expert partition.
        full = full_fine_tuning(self.model)

        @cache
        def mesh(device: str, inner: DeviceMesh | None = None) -> DeviceMesh:
            if inner is None:
                return DeviceMesh.from_group(ep.group, device)
            # EP owns contiguous expert intervals. Within each interval E-FSDP
            # can shard the expert axis again, or shard a projection dimension.
            # Prepend EP so DCP computes global offsets in checkpoint order.
            assert inner.mesh_dim_names is not None
            # The optimizer can transpose the replica and compute axes.
            owners = torch.arange(ep.group.size(), device="cpu")
            ranks = inner.mesh.unsqueeze(-1) - ep.group.rank() + owners
            return DeviceMesh.from_group(
                [ep.group, *inner.get_all_groups()],
                device,
                ranks.movedim(-1, 0),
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
                    # owner's layout for CPU state without a GPU copy.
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
            owner = value
            weight = value
            if isinstance(self.optimizer, MasterAdamW) and (
                name in moments or isinstance(local(value), MXFP8Parameter)
            ):
                owner = self.optimizer.state_parameter(value)
                if full and self.optimizer.needs_master(value):
                    weight = owner
            weights[name] = view(model[name], weight)
            if name in moments:
                moments[name] = {
                    key: view(moment, owner, scalar=key == "step")
                    if isinstance(moment, torch.Tensor) and not (key == "step" and full)
                    else moment
                    for key, moment in moments[name].items()
                }
        return weights, {**optimizer, "state": moments}

    def _masters(self) -> Iterator[tuple[str, torch.Tensor, OptimizerShard | None]]:
        opt = self.optimizer
        if not isinstance(opt, MasterAdamW) or not full_fine_tuning(self.model):
            return
        trained = {p for group in opt.param_groups for p in group["params"]}
        shards = opt.shards or {}
        for name, param in self.model.named_parameters():
            if param in trained and param.requires_grad and opt.needs_master(param):
                yield name, param, shards.get(param)

    def _aliases(self) -> Iterator[tuple[str, str]]:
        if full_fine_tuning(self.model):
            names = {}
            for name, param in self.model.named_parameters(remove_duplicate=False):
                canonical = names.setdefault(param, name)
                if param.requires_grad and canonical != name:
                    yield name, canonical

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
        masters = {}
        for name, param, shard in self._masters():
            master = opt.state[param].pop("master")
            if not self.optimizer.state.get(param) and not isinstance(
                local(param), MXFP8Parameter
            ):
                # Before the first update a dense compute weight is authoritative.
                local(master).copy_(
                    shard.view(param.detach()) if shard else local(param.detach())
                )
            masters[name] = master
        model_state, optimizer_state = get_state_dict(self.model, opt)
        model_state.update(masters)
        return self._checkpoint(model_state, optimizer_state)

    def model_state_dict(self) -> dict:
        """DCP destination for a weights-only load, with no Adam allocations."""
        weights = get_model_state_dict(self.model)
        if isinstance(self.optimizer, MasterAdamW):
            self.optimizer.synchronize_offload()
            for name, param, _ in self._masters():
                if isinstance(local(param), MXFP8Parameter):
                    entry = self.optimizer.state.get(param)
                    weights[name] = (
                        entry["master"]
                        if entry
                        else self.optimizer.initial_masters[param]
                    )
        return self._checkpoint(weights, None)

    def _checkpoint(self, model_state: dict, optimizer_state: dict | None) -> dict:
        for alias, _ in self._aliases():
            del model_state[alias]
        model_state, saved = self._expert_views(
            model_state, optimizer_state or {"state": {}}, loading=False
        )
        # Only the writer requests shared storage from DCP on load.
        for name, _ in self._shared_readers():
            del model_state[name]
        state = {"model": model_state, "step": self.step}
        if optimizer_state is not None:
            state["optimizer"] = saved
        model = self.model
        if isinstance(model, Model) and model.max_lora_config is not None:
            # One DCP leaf keeps the schema independent of which slots are vacant.
            state["adapter_layout"] = json.dumps(
                {
                    "max_lora_config": model.max_lora_config,
                    "configs": model.lora_adapters,
                },
                default=asdict,
            )
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        model = self.model
        if isinstance(model, Model) and model.max_lora_config is not None:
            from .adapters import set_adapter_layout

            if "adapter_layout" not in state_dict:
                raise ValueError("checkpoint is missing the dynamic adapter layout")
            layout = json.loads(state_dict["adapter_layout"])
            if (
                "max_lora_config" not in layout
                or LoRAConfig(**layout["max_lora_config"]) != model.max_lora_config
            ):
                raise ValueError(
                    "checkpoint maximum LoRA configuration differs from model"
                )
            configs = tuple(
                LoRAConfig(**c) if c is not None else None for c in layout["configs"]
            )
            # Check count and all logical ranks before changing any layer.
            set_adapter_layout(model, configs)
        elif "adapter_layout" in state_dict:
            raise ValueError("checkpoint requires a dynamic adapter model")

        model_state, saved = self._expert_views(
            state_dict["model"].copy(),
            state_dict.get("optimizer", {"state": {}}),
            loading=True,
        )
        # DCP finished the writer's reads before handing us the state dict.
        model_state.update(self._shared_readers())
        self._restore_adam(model_state, saved if "optimizer" in state_dict else None)
        for alias, name in self._aliases():
            model_state[alias] = model_state[name]
        set_model_state_dict(self.model, model_state)
        self.step = state_dict["step"]
        # Restoring frozen expert weights invalidates the prepared operands
        # referenced by captured kernels. Rebuild before the next request.
        if (graphs := getattr(model, "_moe_graphs", None)) is not None:
            from .train import _warmup_moe_graphs

            graphs.close()
            _warmup_moe_graphs(model)

    def _restore_adam(self, model: dict, saved: dict | None) -> None:
        # A step of -1 marks a parameter that has never had a gradient.
        active = {
            name: entry.copy()
            for name, entry in (saved["state"] if saved is not None else {}).items()
            if entry["step"].item() != -1
        }

        # DCP loaded the exact master into its destination shard. Recreate
        # compute replicas using the same cast and gather as an AdamW update.
        replicas = {}
        for name, param, shard in self._masters():
            weight = param.detach()
            master = model[name]
            if name in active:
                active[name]["master"] = master
            elif isinstance(local(weight), MXFP8Parameter):
                assert isinstance(self.optimizer, MasterAdamW)
                entry = self.optimizer.state.get(param)
                owner = (
                    entry["master"] if entry else self.optimizer.initial_masters[param]
                )
                local(owner).copy_(local(master))
                if saved is not None:
                    self.optimizer.initial_masters[param] = owner
            elif saved is None:
                continue
            if shard:
                replicas[weight] = shard
            target = shard.view(weight) if shard else local(weight)
            target.copy_(local(master), non_blocking=True)
            model[name] = weight
        for group, params in buckets(list(replicas), replicas):
            assert group is not None
            gather_weights(params, replicas, group)

        if saved is None:
            return
        opt = self._adam_template(moments=False)
        set_optimizer_state_dict(
            self.model,
            opt,
            {**saved, "state": active},
            options=StateDictOptions(strict=False),
        )
        self.optimizer.load_state_dict(opt.state_dict())
