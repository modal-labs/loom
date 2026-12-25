"""Save and restore a single LoRA adapter.

LoRA keeps the base weights frozen. To reuse an adapter on the same base
model, save its configuration and weights. Include its optimizer state to
resume training.

For linear layers, Loom targets Hugging Face's PEFT LoRA checkpoint format
(`adapter_config.json` and `adapter_model.safetensors`). When experts share
LoRA factors, Loom uses its own format to preserve that sharing.

See https://huggingface.co/docs/peft/en/developer_guides/checkpoint for the
PEFT file layout.

Full fine-tuning changes the base weights too. Use
`loom.training_state.TrainingState` with PyTorch distributed checkpointing
to save the model, optimizer and training step together.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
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


@dataclass(frozen=True)
class LoRASnapshot:
    """One slot in Loom's native layout, detached on CPU.

    The config and tensor names match the native files. Weights retain Loom's
    live B scaling (alpha / rank) to allow exact replay. Expert rows are in
    global order. Optimizer keys append the Adam field to the weight name,
    e.g. ".exp_avg". A zero ".step" denotes a leaf that has never stepped.
    """

    config: dict[str, Any]
    weights: dict[str, Tensor]
    optimizer_state: dict[str, Tensor] | None = None

    def _identity(self) -> bytes:
        """Reject divergent per-rank inputs before a distributed restore."""
        digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode())
        for values in (self.weights, self.optimizer_state or {}):
            for key, value in sorted(values.items()):
                digest.update(repr((key, value.dtype, value.shape)).encode())
                digest.update(value.detach().contiguous().view(torch.uint8).numpy())
        return digest.digest()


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
        if not factors.up_A.size(0):
            continue
        for projection, axes in _EXPERT_AXES.items():
            if projection == "gate_proj" and not factors.gated:
                continue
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
            if layer.lora_target
            and requested.rank_for(layer.lora_target, layer.projection)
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
    # The frozen vision tower is absent from the trainer but present when
    # PEFT attaches these adapters to the original multimodal checkpoint.
    inactive_names.update(getattr(model, "vision_projection_names", ()))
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
        axes = deepcopy(_EXPERT_AXES)
        if not any(bank.gated for bank in active_experts.values()):
            del axes["gate_proj"]
        config.update(
            format=getattr(model, "expert_adapter_format", _EXPERT_FORMAT),
            expert_axis=axes,
            target_modules=targets + [f"experts.{p}" for p in axes],
        )
        files = _EXPERT_FILES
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
        files = _PEFT_FILES
    if any(param.is_meta for param in weights.values()):
        raise ValueError("Materialize the adapter parameters before checkpoint I/O")
    return config, weights, files


def _snapshot_config(config: dict[str, Any], slot: AdapterSlot) -> LoRAConfig:
    """Infer logical targets. The full config and key set are checked before writing."""
    targets = config.get("target_modules")
    if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
        raise ValueError("Expected a list of adapter target_modules")
    layers = {
        path: layer
        for path, layer in slot.model.named_modules()
        if isinstance(layer, LoRALinear)
    }
    saved = [
        layer
        for path, layer in layers.items()
        if path in targets or path.rsplit(".", 1)[-1] in targets
    ]
    enabled = {layer.lora_target for layer in saved}
    attention = {
        layer.projection
        for layer in layers.values()
        if layer.lora_target == "train_attn"
    }
    kept = {layer.projection for layer in saved} & attention
    spec = LoRAConfig(
        rank=config.get("r", 0),
        train_attn="train_attn" in enabled,
        train_mlp="train_mlp" in enabled or "expert_axis" in config,
        train_unembed="train_unembed" in enabled,
        alpha=config.get("lora_alpha"),
        attn_targets=tuple(kept) if kept and kept < attention else None,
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
    if isinstance(optimizer, MasterAdamW) and not empty:
        # Snapshot copies of host moments read them directly on the CPU.
        optimizer.synchronize_offload()
    states = {}
    for key, param in params.items():
        if param not in groups:
            raise ValueError(f"The optimizer does not train {key}")
        master = isinstance(optimizer, MasterAdamW) and optimizer.needs_master(param)
        if empty:
            state = adam_state(
                param,
                groups[param],
                master=master,
                staging=param.device,
                offload_optimizer_state=isinstance(optimizer, MasterAdamW)
                and param in optimizer.offloaded,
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
    key: str,
    value: Tensor,
    target: Tensor,
    ep: ExpertParallel | None,
    *,
    scale: float = 1,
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
    if value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"Expected a dense CPU tensor for {key}")
    if scale != 1 and key.endswith(".lora_B.weight"):
        value = value * scale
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


def _finish_snapshot(device: torch.device, write: Callable[[], None] | None) -> None:
    """Publish or join the writer, propagating failure to the other ranks."""
    success = False
    try:
        if write is not None:
            write()
        success = True
    finally:
        if dist.is_initialized():
            status = torch.tensor(int(success), device=device)
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
            success = bool(status.item())
    if not success:
        raise RuntimeError("Another rank failed to export the adapter")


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


def _stage_snapshot(
    model: nn.Module,
    directory: str | Path,
    slot: int,
    optimizer: torch.optim.Optimizer | None,
    *,
    collective: bool,
    stream: torch.cuda.Stream | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
) -> Callable[[], None] | None:
    snapshot = _capture_adapter(
        model,
        slot,
        optimizer,
        collective=collective,
        stream=stream,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        directory=str(directory),
    )
    if snapshot is None:
        return None
    return partial(_write_snapshot, Path(directory), snapshot)


@torch.no_grad()
def _capture_adapter(
    model: nn.Module,
    slot: int,
    optimizer: torch.optim.Optimizer | None,
    *,
    collective: bool,
    stream: torch.cuda.Stream | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    directory: str | None = None,
) -> LoRASnapshot | None:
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
        config, params, _ = _adapter(model, base_model_name_or_path, revision, slot)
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
        request = (slot, config, optimizer is not None, directory, layout)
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
    return LoRASnapshot(config, tensors, None if optimizer is None else moments)


def _write_snapshot(directory: Path, snapshot: LoRASnapshot) -> None:
    from safetensors.torch import save_file

    config, tensors, moments = (
        snapshot.config,
        snapshot.weights,
        snapshot.optimizer_state,
    )
    config_name, weights_name = (
        _EXPERT_FILES if "expert_axis" in config else _PEFT_FILES
    )
    scale = config["lora_alpha"] / config["r"]
    for key, value in tensors.items():
        if scale != 1 and key.endswith(".lora_B.weight"):
            # Files hold PEFT's B. The live factor is alpha / rank times it.
            value.div_(scale)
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
    source: str | Path | LoRASnapshot,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    adapter_slot: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
    optimizer_state: bool = False,
) -> Callable[[], None]:
    """Read and validate a snapshot before replacing any live state."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if isinstance(source, LoRASnapshot):
        actual, state, saved = source.config, source.weights, source.optimizer_state
        files = None
    else:
        directory = Path(source)
        matches = [
            pair
            for pair in (_PEFT_FILES, _EXPERT_FILES)
            if (directory / pair[0]).is_file()
        ]
        if len(matches) != 1:
            raise ValueError("Expected exactly one PEFT or Loom adapter config")
        files = matches[0]
        actual = json.loads((directory / files[0]).read_text())
        weights = directory / files[1]
        moments = directory / _OPTIMIZER_FILE
        if optimizer_state and moments.is_file():
            # _write_snapshot replaces weights before publishing new moments.
            # Keep the inode alive until both files are open to prevent reuse.
            with weights.open("rb") as original:
                state = load_file(weights)
                with safe_open(moments, framework="pt") as reader:
                    if not os.path.samefile(original.fileno(), weights):
                        raise RuntimeError("Adapter checkpoint changed during load")
                    saved = {k: reader.get_tensor(k) for k in reader.keys()}
        else:
            state = load_file(weights)
            saved = None

    slot = None
    requested = None
    if getattr(model, "max_lora_rank", None) is not None:
        slot = AdapterSlot(model, adapter_slot)
        requested = _snapshot_config(actual, slot)
    config, params, expected_files = _adapter(
        model, base_model_name_or_path, revision, adapter_slot, requested
    )
    if files is not None and files != expected_files:
        raise ValueError("Snapshot requires a model with the matching LoRA scope")
    _check_config(actual, config)
    scale = config["lora_alpha"] / config["r"] if files is not None else 1
    if state.keys() != params.keys():
        raise ValueError(
            f"Adapter tensor keys differ: {sorted(state.keys() ^ params.keys())}"
        )
    states: dict[str, dict[str, Tensor]] = {}
    if optimizer_state:
        if optimizer is None:
            raise ValueError("Restoring optimizer state requires the optimizer")
        if saved is None:
            raise ValueError("Snapshot was saved without optimizer state")
        states = _adam_states(optimizer, params, empty=True)
        expected = {f"{key}.{n}" for key, entry in states.items() for n in entry}
        if saved.keys() != expected:
            raise ValueError(
                f"Optimizer state keys differ: {sorted(saved.keys() ^ expected)}"
            )
        state = state | saved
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
            value = _owned_rows(name, state[name], view, owner, scale=scale)
            if not target.ndim:
                # Judge every saved row, so all ranks accept or all refuse.
                step = value[0]
                if not ((state[name] == step).all() and step >= 0 and step % 1 == 0):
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
