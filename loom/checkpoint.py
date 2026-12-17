"""PEFT linear adapters and Loom snapshots with shared expert factors."""

from __future__ import annotations

import errno
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.optim import Adam, AdamW

from .adapters import AdapterSlot, agree_on_adapter
from .layers import LoRALinear
from .layers.expert_lora import ExpertLoRA
from .layers.lora_config import LoRAConfig
from .optimizer.adam import MasterAdamW, adam_state
from .parallelism import ExpertParallel, expert_shards

_PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors")
_EXPERT_FILES = ("loom_adapter_config.json", "loom_adapter.safetensors")
_OPTIMIZER_FILE = "loom_optimizer.safetensors"
_EXPERT_FORMAT = "loom.gpt_oss_lora.v1"
_EXPERT_AXES = {
    "gate_proj": {"lora_A": None, "lora_B": 0},
    "up_proj": {"lora_A": None, "lora_B": 0},
    "down_proj": {"lora_A": 0, "lora_B": None},
}


def _slot_weights(
    layers: Mapping[str, LoRALinear], experts: Mapping[str, ExpertLoRA], slot: int
) -> dict[str, Tensor]:
    weights = {
        f"{path}.{key}.weight": getattr(layer.adapter_for_slot(slot), key).weight
        for path, layer in layers.items()
        if layer.adapter_for_slot(slot).lora_A.out_features
        for key in ("lora_A", "lora_B")
    }
    for path, layer in experts.items():
        bank = path.removesuffix(".expert_lora")
        factors = layer.adapter_for_slot(slot)
        if not factors.gate_A.size(0):
            continue
        for projection, axes in _EXPERT_AXES.items():
            for factor in axes:
                attr = (
                    f"{projection.removesuffix('_proj')}_{factor.removeprefix('lora_')}"
                )
                weights[f"{bank}.{projection}.{factor}.weight"] = getattr(factors, attr)
    return weights


def _adapter(
    model: nn.Module,
    base_model_name_or_path: str | None,
    revision: str | None,
    slot: int,
    requested: LoRAConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Tensor], tuple[str, str]]:
    dynamic = getattr(model, "max_lora_rank", None) is not None
    if not dynamic and (
        isinstance(model, FSDPModule)
        or getattr(model, "expert_parallel", None) is not None
    ):
        raise ValueError(
            "Adapter files require unsharded weights. Use TrainingState with "
            "torch.distributed.checkpoint on all ranks for FSDP or EP."
        )
    known_base = getattr(model, "base_model_name_or_path", None)
    known_revision = getattr(model, "base_model_revision", None)
    if (
        known_base
        and base_model_name_or_path is not None
        and known_base != base_model_name_or_path
    ):
        raise ValueError("base_model_name_or_path conflicts with the loaded base")
    if known_revision and revision is not None and known_revision != revision:
        raise ValueError("revision conflicts with the loaded base")
    base = known_base or base_model_name_or_path
    if not base:
        raise ValueError(
            "Supply base_model_name_or_path identifying the exact base weights"
        )

    layers = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    experts = {
        name: cast(ExpertLoRA, module)
        for name, module in model.named_modules()
        if name.endswith(".expert_lora")
    }
    if not (layers or experts):
        raise ValueError("Model has no Loom LoRA layers")
    bank_sizes = {m.num_adapters for m in (*layers.values(), *experts.values())}
    if len(bank_sizes) != 1:
        raise ValueError("adapter bank sizes differ across layers")
    num_adapters = bank_sizes.pop()
    if type(slot) is not int or not 0 <= slot < num_adapters:
        raise ValueError(f"adapter_slot must be in [0, {num_adapters})")
    if dynamic:
        requested = requested or getattr(model, "lora_adapters")[slot]
        if requested is None:
            raise ValueError(f"Adapter slot {slot} is unloaded")
    adapters = getattr(model, "lora_adapters", ())
    spec = requested or (adapters[slot] if slot < len(adapters) else None)
    if requested is None:
        active_dense = {
            path: layer
            for path, layer in layers.items()
            if layer.adapter_for_slot(slot).rank
        }
        active_experts = {
            path: layer
            for path, layer in experts.items()
            if layer.adapter_for_slot(slot).rank
        }
        ranks = {
            layer.adapter_for_slot(slot).rank
            for layer in (*active_dense.values(), *active_experts.values())
        }
        if len(ranks) != 1:
            raise ValueError(
                "Expected one shared rank for all active layers in the slot"
            )
        rank = ranks.pop()
    else:
        active_dense = {
            path: layer
            for path, layer in layers.items()
            if layer.lora_target and getattr(requested, layer.lora_target)
        }
        active_experts = experts if requested.train_mlp else {}
        rank = requested.rank

    # PEFT suffixes must identify exactly the selected modules. A numeric leaf
    # such as Sequential's '0' also matches decoder blocks and expert containers.
    inactive_names = {
        path.rsplit(".", 1)[-1]
        for path, _ in model.named_modules()
        if path not in active_dense
        and not {"extra_adapters", "expert_lora", "lora_A", "lora_B"}.intersection(
            path.split(".")
        )
    }
    targets = sorted(
        {
            path
            if path.rsplit(".", 1)[-1] in inactive_names
            else path.rsplit(".", 1)[-1]
            for path in active_dense
        }
    )
    config = {
        "base_model_name_or_path": base,
        "revision": known_revision or revision,
        "r": rank,
        "lora_alpha": rank if spec is None or spec.alpha is None else spec.alpha,
        "target_modules": targets,
    }
    weights = _slot_weights(active_dense, active_experts, slot)
    if active_experts:
        validate = getattr(model, "validate_adapter_snapshot", None)
        if validate is None:
            raise ValueError(
                "Expert adapter snapshots require model-specific validation"
            )
        validate(set(active_experts), set(active_dense))
        exported = {
            id(param)
            for other in range(num_adapters)
            for param in _slot_weights(layers, experts, other).values()
        }
        if any(
            param.requires_grad and id(param) not in exported
            for param in model.parameters()
        ):
            raise ValueError(
                "The model has trainable parameters outside the expert adapter snapshot"
            )
        config.update(
            format=getattr(model, "expert_adapter_format", _EXPERT_FORMAT),
            expert_axis=deepcopy(_EXPERT_AXES),
            target_modules=targets + [f"experts.{p}" for p in _EXPERT_AXES],
        )
    else:
        weights = {f"base_model.model.{key}": value for key, value in weights.items()}
        config.update(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            bias="none",
            lora_dropout=0.0,
            fan_in_fan_out=False,
            inference_mode=True,
        )
    if any(param.is_meta for param in weights.values()):
        raise ValueError("Materialize the adapter parameters before checkpoint I/O")
    return config, weights, _snapshot_files(config)


def _snapshot_files(config: dict[str, Any]) -> tuple[str, str]:
    return _EXPERT_FILES if "expert_axis" in config else _PEFT_FILES


def _snapshot_config(directory: Path, slot: AdapterSlot) -> LoRAConfig:
    """Infer logical targets. The full config and key set are checked before writing."""
    names = [
        name
        for name in (_PEFT_FILES[0], _EXPERT_FILES[0])
        if (directory / name).is_file()
    ]
    if len(names) != 1:
        raise ValueError("Expected exactly one PEFT or Loom adapter config")
    config = json.loads((directory / names[0]).read_text())
    targets = config.get("target_modules")
    if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
        raise ValueError("Expected a list of adapter target_modules")
    enabled = {
        layer.lora_target
        for path, layer in slot.model.named_modules()
        if isinstance(layer, LoRALinear)
        and (path in targets or path.rsplit(".", 1)[-1] in targets)
    }
    spec = LoRAConfig(
        rank=config.get("r"),
        train_attn="train_attn" in enabled,
        train_mlp="train_mlp" in enabled or names[0] == _EXPERT_FILES[0],
        train_unembed="train_unembed" in enabled,
        alpha=config.get("lora_alpha"),
    )
    slot.validate(spec)
    return spec


def _expert_leaves(model: nn.Module) -> set[nn.Parameter]:
    # Expert leaves keep one row per expert, with or without expert parallelism.
    return (
        expert_shards(model) if hasattr(model, "expert_sharded_parameters") else set()
    )


def _logical_view(key: str, param: Tensor, rank: int, rows: int) -> Tensor:
    if not param.ndim:
        # Adam's step counter travels once per expert row, like its moments,
        # so a snapshot does not depend on the EP degree that saved it.
        return param.expand(rows)
    axis = -2 if key.endswith(".lora_A.weight") else -1
    return param if param.size(axis) == rank else param.narrow(axis, 0, rank)


def _adam_states(
    optimizer: torch.optim.Optimizer, params: Mapping[str, Tensor], *, empty: bool
) -> dict[str, dict[str, Tensor]]:
    """Each leaf's AdamW state. A leaf that never stepped has zero moments at step 0."""
    if type(optimizer) not in (Adam, AdamW, MasterAdamW):
        raise TypeError(
            "Adapter optimizer state supports torch.optim.Adam, AdamW and Loom "
            f"MasterAdamW only, got {type(optimizer).__qualname__}"
        )
    groups = {p: group for group in optimizer.param_groups for p in group["params"]}
    master = isinstance(optimizer, MasterAdamW)
    states = {}
    for key, param in params.items():
        if param not in groups:
            raise ValueError(f"The optimizer does not train {key}")
        if empty:
            state = adam_state(
                param, groups[param], master=master, staging=param.device
            )
        elif not (state := optimizer.state.get(param)):
            # Saving a fresh slot must not allocate a whole optimizer on the GPU.
            # Broadcast zeros from a scalar. Preserve the initial FP32 master.
            state = adam_state(param.new_empty(()), groups[param], master=master)
            for name, value in state.items():
                if name == "master":
                    state[name] = param.detach().float()
                elif name != "step":
                    state[name] = value.expand_as(param)
        states[key] = state
    return states


def _owned_rows(
    key: str, value: Tensor, target: Tensor, ep: ExpertParallel | None
) -> Tensor:
    """Validate a saved tensor, selecting this rank's experts from global order."""
    if ep is not None:
        experts = ep.group.size() * target.size(0)
        if value.ndim != target.ndim or value.size(0) != experts:
            raise ValueError(
                f"Incompatible adapter tensor {key}: expected global expert order"
            )
        value = value.narrow(0, ep.group.rank() * target.size(0), target.size(0))
    if value.shape != target.shape or not value.is_floating_point():
        raise ValueError(
            f"Incompatible adapter tensor {key}: {value.shape}, {value.dtype}"
        )
    # Check the destination precision before replacing a live slot. A bad
    # moment can poison a healthy adapter on its very next update.
    if value.numel():
        lo, hi = torch.aminmax(value)
        bound = torch.finfo(target.dtype).max
        if not (-bound <= lo.item() and hi.item() <= bound):
            raise ValueError(f"Nonfinite or out-of-range adapter tensor {key}")
        if key.endswith((".exp_avg_sq", ".max_exp_avg_sq")) and lo.item() < 0:
            raise ValueError(f"Negative Adam second moment in {key}")
    return value


def _check_config(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    # Ordinary PEFT may reorder target_modules and omit fields with default values.
    actual = dict(actual)
    for key, value in expected.items():
        if key == "inference_mode":
            continue
        default = {"bias": "none", "fan_in_fan_out": False, "lora_dropout": 0.0}.get(
            key
        )
        if (
            key == "target_modules"
            and isinstance(actual.get(key), list)
            and all(isinstance(name, str) for name in actual[key])
        ):
            actual[key] = sorted(actual[key])
            value = sorted(value)
        if actual.get(key, default) != value:
            raise ValueError(
                f"Incompatible adapter {key}: expected {value!r}, got {actual.get(key)!r}"
            )
    for key in (
        "rank_pattern",
        "alpha_pattern",
        "use_dora",
        "use_rslora",
        "use_qalora",
        "lora_bias",
        "alora_invocation_tokens",
        "modules_to_save",
        "layer_replication",
        "target_parameters",
        "trainable_token_indices",
        "arrow_config",
    ):
        if actual.get(key):
            raise ValueError(f"Unsupported adapter configuration {key}")
    if actual.get("init_lora_weights", True) not in (True, False, "gaussian"):
        raise ValueError("Unsupported adapter init_lora_weights for an unchanged base")


def _finish_snapshot[T](
    device: torch.device, write: Callable[[], T] | None
) -> T | None:
    """Publish or join the writer, propagating failure to the other ranks."""
    success = False
    try:
        result = write() if write is not None else None
        success = True
    finally:
        if dist.is_initialized():
            status = torch.tensor(int(success), device=device)
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
            success = bool(status.item())
    if not success:
        raise RuntimeError("Another rank failed to export the adapter")
    return result


def save_adapter(
    model: nn.Module,
    directory: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Save one unmerged adapter slot, using the native format for expert factors.

    Use a new/empty directory or an existing matching snapshot. The caller supplies
    the base identity for custom models. Pretrained presets provide their own.
    With dynamic EP all ranks participate and rank zero writes the snapshot.
    Pass the optimizer to also save the slot's AdamW state. Pending gradients
    are not saved.
    """
    write = _stage_snapshot(
        model,
        directory,
        adapter_slot,
        optimizer,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        collective=getattr(model, "expert_parallel", None) is not None,
    )
    if getattr(model, "expert_parallel", None) is not None:
        _finish_snapshot(next(model.parameters()).device, write)
    elif write is not None:
        write()


class _InMemory:
    """Explicit capture request, distinct from an invalid save path."""


@torch.no_grad()
def _stage_snapshot(
    model: nn.Module,
    destination: str | Path | _InMemory,
    slot: int,
    optimizer: torch.optim.Optimizer | None,
    *,
    collective: bool,
    stream: torch.cuda.Stream | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
) -> Callable[[], AdapterSnapshot] | None:
    """Schedule copies in collective order. Only the writer keeps host tensors."""
    ep = getattr(model, "expert_parallel", None)
    device = next(model.parameters()).device
    writer = not collective or dist.get_rank() == 0
    tensors: dict[str, Tensor] = {}
    moments: dict[str, Tensor] = {}
    copies: list[tuple[Tensor, Tensor | None, bool]] = []
    # Keep at most one snapshot's worth of pinned memory, capped even when
    # exporting large expert banks with moments. The rest uses pageable RAM.
    pin_budget = 4 << 30 if stream is not None else 0
    request = None
    try:
        directory = None if isinstance(destination, _InMemory) else Path(destination)
        config, params, _ = _adapter(model, base_model_name_or_path, revision, slot)
        widths = _gdn_widths(model) if writer and directory is None else {}
        experts = _expert_leaves(model)
        states = (
            {} if optimizer is None else _adam_states(optimizer, params, empty=False)
        )
        layout = []
        for key, param in params.items():
            entries = {key: param}
            entries.update(
                (f"{key}.{n}", v) for n, v in sorted(states.get(key, {}).items())
            )
            rows = len(param) if param in experts else 1
            gather = ep is not None and param in experts
            for name, value in entries.items():
                value = _logical_view(key, value.detach(), config["r"], rows)
                shape = value.shape
                if gather:
                    shape = torch.Size((ep.group.size() * len(value), *shape[1:]))
                    layout.append((name, shape, value.dtype))
                dst = None
                if writer:
                    size = shape.numel() * value.element_size()
                    pin = value.is_cuda and size <= pin_budget
                    dst = torch.empty(
                        shape, dtype=value.dtype, device="cpu", pin_memory=pin
                    )
                    if pin:
                        pin_budget -= size
                    (tensors if name == key else moments)[name] = dst
                if writer or gather:
                    copies.append((value, dst, gather))
        path = None if directory is None else str(directory)
        request = (slot, config, optimizer is not None, path, layout)
    finally:
        if collective:
            # Every rank must finish validation and host allocation before the
            # first EP gather. A local exception otherwise strands its peers.
            agree_on_adapter(device, request, "save")

    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for value, dst, gather in copies:
            if stream is not None and value.is_cuda:
                value.record_stream(stream)
            if gather:
                # Use one factor of scratch, released on the same stream as its copy.
                assert ep is not None
                value = value.to(device).contiguous()
                full = value.new_empty((ep.group.size() * len(value), *value.shape[1:]))
                dist.all_gather_into_tensor(full, value, group=ep.group)
                value = full
            if dst is not None:
                dst.copy_(value, non_blocking=stream is not None)
    if not writer:
        return None
    return partial(
        _finalize_snapshot,
        directory,
        config,
        tensors,
        None if optimizer is None else moments,
        widths,
    )


def _finalize_snapshot(
    directory: str | Path | None,
    config: dict[str, Any],
    tensors: dict[str, Tensor],
    moments: dict[str, Tensor] | None,
    widths: dict[str, tuple[int, int, int]],
) -> AdapterSnapshot:
    # Copies are now complete. Restore PEFT's B once, before export or reuse.
    scale = config["lora_alpha"] / config["r"]
    if scale != 1:
        for key, value in tensors.items():
            if key.endswith(".lora_B.weight"):
                value.div_(scale)
    snapshot = AdapterSnapshot(config, tensors, moments, widths)
    if directory is not None:
        snapshot.save(directory)
    return snapshot


def _gdn_widths(model: nn.Module) -> dict[str, tuple[int, int, int]]:
    from .layers.gated_delta import GatedDeltaNet

    return {
        f"{path}.in_proj_qkv": layer.widths
        for path, layer in model.named_modules()
        if isinstance(layer, GatedDeltaNet)
    }


def _sglang_factor(
    name: str, value: Tensor, widths: dict[str, tuple[int, int, int]]
) -> list[tuple[str, Tensor]]:
    """Use a singleton expert axis on shared factors and unpack GDN Q/K/V."""
    if ".experts." in name and value.ndim == 2:
        value = value.unsqueeze(0)
    module, factor, _ = name.rsplit(".", 2)
    if module not in widths:
        return [(name, value)]
    # The three projections share their input factor. Each output factor
    # owns consecutive rows of B, with V potentially wider than Q and K.
    pieces = (
        (value, value.clone(), value.clone())
        if factor == "lora_A"
        else value.split(widths[module])
    )
    return [
        (name.replace("in_proj_qkv", f"in_proj_{part}"), piece)
        for part, piece in zip("qkv", pieces, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class AdapterSnapshot:
    """Independent CPU copies in the same format as a saved adapter directory."""

    config: dict[str, Any]
    weights: dict[str, Tensor]
    optimizer_state: dict[str, Tensor] | None
    _widths: dict[str, tuple[int, int, int]] = field(repr=False)

    def sglang_weights(self) -> dict[str, Tensor]:
        """Return bare HF keys in serving layout, sharing storage where possible."""
        return {
            name: value
            for key, tensor in self.weights.items()
            for name, value in _sglang_factor(
                key.removeprefix("base_model.model."), tensor, self._widths
            )
        }

    def save(self, directory: str | Path) -> None:
        """Write the captured adapter locally without any rank synchronization."""
        from safetensors.torch import save_file

        directory = Path(directory)
        config, tensors, moments = self.config, self.weights, self.optimizer_state
        config_name, weights_name = _snapshot_files(config)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            staging = Path(tmp)
            (staging / config_name).write_text(json.dumps(config, indent=2) + "\n")
            save_file(tensors, staging / weights_name, metadata={"format": "pt"})
            if moments is not None:
                save_file(moments, staging / _OPTIMIZER_FILE, metadata={"format": "pt"})
            try:
                staging.rename(directory)
            except OSError as error:
                if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
                # Readers of an existing snapshot see either complete set of weights.
                current = json.loads((directory / config_name).read_text())
                _check_config(current, config)
                # An interrupted save never leaves moments beside other weights.
                (directory / _OPTIMIZER_FILE).unlink(missing_ok=True)
                (staging / weights_name).replace(directory / weights_name)
                if moments is not None:
                    (staging / _OPTIMIZER_FILE).replace(directory / _OPTIMIZER_FILE)


@torch.no_grad()
def load_adapter(
    model: nn.Module,
    directory: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
    optimizer_state: bool = False,
) -> None:
    """Restore one adapter slot in place after validating the snapshot and base identity.

    The slot's AdamW state starts fresh unless optimizer_state restores the
    state saved beside the weights.
    """
    _stage_adapter(
        model,
        directory,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        adapter_slot=adapter_slot,
        optimizer=optimizer,
        optimizer_state=optimizer_state,
    )()


@torch.no_grad()
def _stage_adapter(
    model: nn.Module,
    directory: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
    optimizer_state: bool = False,
) -> Callable[[], None]:
    """Read and validate a snapshot before replacing any live state."""
    from safetensors.torch import load_file

    directory = Path(directory)
    slot = None
    requested = None
    if getattr(model, "max_lora_rank", None) is not None:
        slot = AdapterSlot(model, adapter_slot)
        requested = _snapshot_config(directory, slot)
    config, params, (config_name, weights_name) = _adapter(
        model, base_model_name_or_path, revision, adapter_slot, requested
    )
    if not (directory / config_name).is_file() and any(
        (directory / name).is_file() for name in (_PEFT_FILES[0], _EXPERT_FILES[0])
    ):
        raise ValueError("Snapshot requires a model with the matching LoRA scope")
    _check_config(json.loads((directory / config_name).read_text()), config)
    state = load_file(directory / weights_name)
    if state.keys() != params.keys():
        raise ValueError(
            f"Adapter tensor keys differ: {sorted(state.keys() ^ params.keys())}"
        )
    states: dict[str, dict[str, Tensor]] = {}
    if optimizer_state:
        if optimizer is None:
            raise ValueError("Restoring optimizer state requires the optimizer")
        if not (directory / _OPTIMIZER_FILE).is_file():
            raise ValueError("Snapshot was saved without optimizer state")
        states = _adam_states(optimizer, params, empty=True)
        expected = {f"{key}.{n}" for key, entry in states.items() for n in entry}
        state.update(saved := load_file(directory / _OPTIMIZER_FILE))
        if saved.keys() != expected:
            raise ValueError(
                f"Optimizer state keys differ: {sorted(saved.keys() ^ expected)}"
            )
    ep = getattr(model, "expert_parallel", None)
    experts = _expert_leaves(model)
    copies = []
    for key, param in params.items():
        entries = {key: param}
        entries.update((f"{key}.{n}", v) for n, v in states.get(key, {}).items())
        owner = ep if param in experts else None
        rows = len(param) if param in experts else 1
        for name, target in entries.items():
            view = _logical_view(key, target, config["r"], rows)
            value = _owned_rows(name, state[name], view, owner)
            if name.endswith(".lora_B.weight") and config["lora_alpha"] != config["r"]:
                value = value * (config["lora_alpha"] / config["r"])
            if not target.ndim:
                # Judge every saved row, so all ranks accept or all refuse.
                saved, step = state[name], value[0]
                if not ((saved == step).all() and step >= 0 and step % 1 == 0):
                    raise ValueError(
                        f"Incompatible adapter tensor {name}: expected one "
                        "nonnegative whole step count"
                    )
                view, value = target, step
            copies.append((view, value))

    @torch.no_grad()
    def commit() -> None:
        if slot is not None:
            slot.reset(requested, optimizer)
        else:
            for param in params.values():
                param.grad = None
                if optimizer is not None:
                    optimizer.state.pop(param, None)
        for target, value in copies:
            target.copy_(value)
        for key, entry in states.items():
            # A leaf that never stepped keeps no state, as after a fresh load.
            if entry["step"].item():
                assert optimizer is not None
                optimizer.state[params[key]] = entry

    return commit
