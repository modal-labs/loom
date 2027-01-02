"""Rank-local streaming weight iterators for Loom models.

Yields each rank's disjoint slice of full model weights or LoRA adapter weights
without EP ``all_gather`` or rank-0 full-model gathering:

- Dense parameters: partitioned round-robin across ranks by decoder layer.
  FSDP2 ``DTensor`` weights all-gather one parameter at a time across the shard
  mesh and are immediately released on non-owning ranks.
- Routed ``ExpertBank`` parameters: each EP rank yields only its local experts
  (split disjointly across data-parallel / E-FSDP peers sharing the same EP
  rank), un-interleaving Loom's internal ``gate_up_proj`` layout on GPU into
  per-expert ``{bank}.{e}.gate_proj.weight``, ``{bank}.{e}.up_proj.weight``,
  and ``{bank}.{e}.down_proj.weight``.
- LoRA adapters: yields each rank's disjoint ``LoRALinear`` and local
  ``ExpertLoRA`` tensors in Loom's native module naming (cast to ``dtype`` on
  GPU), without EP ``all_gather`` or coupling to downstream PEFT/inference
  naming conventions.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from .checkpoint import _logical_view
from .layers import LoRALinear
from .layers.expert_lora import ExpertLoRA
from .models.moe import ExpertBank

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

_SAFETENSORS_TO_TORCH: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
for _code, _attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
    if (_dt := getattr(torch, _attr, None)) is not None:
        _SAFETENSORS_TO_TORCH[_code] = _dt


def _rank_world(process_group: dist.ProcessGroup | None) -> tuple[int, int]:
    if process_group is not None:
        return dist.get_rank(process_group), dist.get_world_size(process_group)
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _ep_layout(
    model: nn.Module, rank: int, world_size: int
) -> tuple[int, int, int, int]:
    """Return ``(ep_size, ep_rank, ep_peers, ep_peer_idx)`` for ``model``."""
    ep = getattr(model, "expert_parallel", None)
    if ep is None:
        return 1, 0, world_size, rank
    ep_size = ep.group.size()
    ep_rank = ep.group.rank()
    if world_size % ep_size != 0:
        raise ValueError(f"EP size {ep_size} does not divide world size {world_size}")
    ep_peers = world_size // ep_size
    ep_peer_idx = rank // ep_size
    return ep_size, ep_rank, ep_peers, ep_peer_idx


def _layer_id(name: str) -> int | None:
    match = _LAYER_RE.search(name)
    return int(match.group(1)) if match else None


def _dense_owner(name: str, world_size: int) -> int:
    if world_size <= 1:
        return 0
    lid = _layer_id(name)
    if lid is not None:
        return lid % world_size
    if "lm_head" in name or name.endswith(".norm.weight"):
        return world_size - 1
    return 0


def _cast_for_plan(
    name: str, tensor: Tensor, plan: Mapping[str, Mapping[str, Any]] | None
) -> Tensor:
    if plan is None:
        return tensor
    spec = plan.get(name)
    if spec is None:
        return tensor
    expected = _SAFETENSORS_TO_TORCH.get(spec["dtype"])
    if expected is not None and tensor.dtype != expected:
        return tensor.to(expected)
    return tensor


def _uninterleave_gate_up(
    gate_up: Tensor, intermediate_size: int
) -> tuple[Tensor, Tensor]:
    """Inverse of ``loader.py``'s ``unflatten(1, (2, inter)).transpose(1, 2).flatten(1, 2)``."""
    pairs = gate_up.unflatten(1, (intermediate_size, 2))
    gate = pairs[:, :, 0, :].contiguous()
    up = pairs[:, :, 1, :].contiguous()
    return gate, up


@torch.no_grad()
def iter_local_weights(
    model: nn.Module,
    *,
    plan: Mapping[str, Mapping[str, Any]] | None = None,
    process_group: dist.ProcessGroup | None = None,
    target_bucket_bytes: int = 256 << 20,
) -> Iterator[list[tuple[str, Tensor]]]:
    """Yield buckets of ``(name, tensor)`` pairs owned by this rank without EP all-gather.

    Every parameter in ``plan`` (or every model parameter when ``plan`` is
    ``None``) is emitted by **exactly one** rank across ``process_group``.
    Loom's interleaved ``ExpertBank.gate_up_proj`` is un-interleaved on GPU into
    per-expert ``{bank}.{e}.gate_proj.weight`` and ``{bank}.{e}.up_proj.weight``
    (or concatenated ``[gate, up]`` when ``plan`` requests a stacked 3D tensor
    on ``ep_size == 1``).

    Args:
        model: Live Loom ``Model`` (unsharded, EP, FSDP2, or EP + E-FSDP).
        plan: Optional mapping from tensor name to ``{"dtype": ...}`` (for
            example a checkpoint weight map). Tensors absent from ``plan`` are
            skipped and dtypes are aligned to ``plan[name]["dtype"]``.
        process_group: Distributed group across all trainer ranks (``None`` uses
            ``WORLD`` if initialized, else single-rank).
        target_bucket_bytes: Soft byte budget per yielded bucket for pipelined
            consumption (default 256 MiB).
    """
    rank, world_size = _rank_world(process_group)
    _, _, ep_peers, ep_peer_idx = _ep_layout(model, rank, world_size)
    convert = getattr(model, "convert_hf_weight", None)
    host_names = set(getattr(model, "host_parameter_names", ()))

    banks: dict[str, ExpertBank] = {
        prefix: mod
        for prefix, mod in model.named_modules()
        if isinstance(mod, ExpertBank)
    }

    bucket: list[tuple[str, Tensor]] = []
    bucket_bytes = 0

    def push(name: str, tensor: Tensor) -> list[tuple[str, Tensor]] | None:
        nonlocal bucket, bucket_bytes
        if plan is not None and name not in plan:
            return None
        out = _cast_for_plan(name, tensor, plan)
        if not out.is_contiguous():
            out = out.contiguous()
        bucket.append((name, out))
        bucket_bytes += out.numel() * out.element_size()
        if target_bucket_bytes > 0 and bucket_bytes >= target_bucket_bytes:
            ready = bucket
            bucket = []
            bucket_bytes = 0
            return ready
        return None

    for name, param in model.named_parameters():
        if name in host_names:
            continue
        parent, _, leaf = name.rpartition(".")
        bank = banks.get(parent)

        if bank is not None and leaf in (
            "gate_up_proj",
            "down_proj",
            "gate_proj",
            "up_proj",
        ):
            start, stop = bank.expert_range
            local_count = stop - start
            per_expert = (
                True
                if plan is None
                else (
                    f"{parent}.{start}.down_proj.weight" in plan
                    or f"{parent}.{start}.gate_proj.weight" in plan
                )
            )

            # E-FSDP DTensors require all ranks in the shard mesh to join full_tensor().
            raw = param.detach()
            full = raw.full_tensor() if isinstance(raw, DTensor) else raw

            if per_expert:
                owned_local = [
                    i for i in range(local_count) if i % ep_peers == ep_peer_idx
                ]
                if not owned_local:
                    del full
                    continue
                if leaf == "gate_up_proj" and bank.activation.gated:
                    idx_t = torch.tensor(owned_local, device=full.device)
                    gate, up = _uninterleave_gate_up(
                        full.index_select(0, idx_t), bank.intermediate_size
                    )
                    del full
                    for k, i in enumerate(owned_local):
                        e = start + i
                        if (
                            ready := push(f"{parent}.{e}.gate_proj.weight", gate[k])
                        ) is not None:
                            yield ready
                        if (
                            ready := push(f"{parent}.{e}.up_proj.weight", up[k])
                        ) is not None:
                            yield ready
                    del gate, up
                else:
                    for i in owned_local:
                        e = start + i
                        if (
                            ready := push(
                                f"{parent}.{e}.{leaf}.weight", full[i].contiguous()
                            )
                        ) is not None:
                            yield ready
                    del full
            else:
                if bank.expert_range != (0, bank.total_experts):
                    del full
                    raise ValueError(
                        f"Plan expects stacked 3D tensor {name!r} but ExpertBank is "
                        f"EP-sharded ({bank.expert_range}/{bank.total_experts})."
                    )
                if _dense_owner(name, world_size) != rank:
                    del full
                    continue
                if leaf == "gate_up_proj" and bank.activation.gated:
                    gate, up = _uninterleave_gate_up(full, bank.intermediate_size)
                    out = torch.cat((gate, up), dim=1)
                    del gate, up, full
                else:
                    out = full
                if convert is not None:
                    out = convert(name, out)
                if (ready := push(name, out)) is not None:
                    yield ready
            continue

        if plan is not None and name not in plan:
            continue
        owner = _dense_owner(name, world_size)
        raw = param.detach()
        if isinstance(raw, DTensor):
            full = raw.full_tensor()
            if owner != rank:
                del full
                continue
            value = full
        else:
            if owner != rank:
                continue
            value = raw
        if convert is not None:
            value = convert(name, value)
        if (ready := push(name, value)) is not None:
            yield ready

    if bucket:
        yield bucket


def lora_slot_metadata(model: nn.Module, *, slot: int = 0) -> dict[str, Any]:
    """Return Loom-native metadata for active LoRA layers in ``slot``.

    Downstream integrators (e.g. Spindle or PEFT exporters) can build whatever
    config schema they need from this metadata without poking private Loom
    attributes.
    """
    layers = {
        path: mod for path, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    experts = {
        path: mod
        for path, mod in model.named_modules()
        if path.endswith(".expert_lora") and isinstance(mod, ExpertLoRA)
    }
    if not (layers or experts):
        raise ValueError("Model has no Loom LoRA layers")

    active_dense = [
        path for path, mod in layers.items() if mod.adapter_for_slot(slot).rank > 0
    ]
    active_experts = [
        path.removesuffix(".expert_lora")
        for path, mod in experts.items()
        if mod.adapter_for_slot(slot).rank > 0
    ]
    ranks = {
        mod.adapter_for_slot(slot).rank
        for mod in (*layers.values(), *experts.values())
        if mod.adapter_for_slot(slot).rank > 0
    }
    if not ranks:
        raise ValueError(f"Adapter slot {slot} has no active LoRA layers")
    if len(ranks) != 1:
        raise ValueError(
            f"Expected one shared rank for all active layers in slot {slot}, got {sorted(ranks)}"
        )
    rank = ranks.pop()

    adapters = getattr(model, "lora_adapters", ())
    spec = adapters[slot] if slot < len(adapters) else None
    alpha = rank if spec is None or spec.alpha is None else spec.alpha
    scale = 1.0 if spec is None else spec.scale

    return {
        "slot": slot,
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "dense_paths": sorted(active_dense),
        "expert_bank_paths": sorted(active_experts),
        "expert_gated": any(
            mod.gated for mod in experts.values() if mod.adapter_for_slot(slot).rank > 0
        ),
        "base_model_name_or_path": getattr(model, "base_model_name_or_path", None),
        "base_model_revision": getattr(model, "base_model_revision", None),
    }


@torch.no_grad()
def iter_local_lora_weights(
    model: nn.Module,
    *,
    slot: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    preserve_live_scale: bool = True,
    per_expert: bool | None = None,
    process_group: dist.ProcessGroup | None = None,
    target_bucket_bytes: int = 64 << 20,
) -> Iterator[list[tuple[str, Tensor]]]:
    """Yield buckets of rank-owned LoRA ``(name, tensor)`` pairs in Loom-native naming.

    Avoids EP ``all_gather`` and full rank-0 adapter gathering:
    - Dense ``LoRALinear`` tensors are owned round-robin by decoder layer and
      emitted as ``{path}.lora_A.weight`` and ``{path}.lora_B.weight``.
    - Shared outer ``ExpertLoRA`` factors (replicated across EP) are emitted
      once by the owning layer rank as 2D ``{bank}.{proj}.{factor}.weight``.
    - Local inner ``ExpertLoRA`` factors are emitted only by their EP rank
      (split disjointly across EP peers) as 2D per-expert
      ``{bank}.{e}.{proj}.{factor}.weight`` when ``per_expert=True`` (default
      when ``ep_size > 1`` or ``world_size > 1``), or 3D
      ``{bank}.{proj}.{factor}.weight`` when ``per_expert=False``.
    - Casts FP32 adapter parameters to ``dtype`` on GPU before yielding and
      preserves Loom's live ``alpha / rank`` baked into ``lora_B`` when
      ``preserve_live_scale=True``.
    """
    rank, world_size = _rank_world(process_group)
    ep_size, _, ep_peers, ep_peer_idx = _ep_layout(model, rank, world_size)
    emit_per_expert = (
        (ep_size > 1 or world_size > 1) if per_expert is None else per_expert
    )

    layers = {
        path: mod for path, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    experts = {
        path: mod
        for path, mod in model.named_modules()
        if path.endswith(".expert_lora") and isinstance(mod, ExpertLoRA)
    }
    banks = {
        path: mod for path, mod in model.named_modules() if isinstance(mod, ExpertBank)
    }

    adapters = getattr(model, "lora_adapters", ())
    spec = adapters[slot] if slot < len(adapters) else None
    scale = 1.0
    if not preserve_live_scale and spec is not None:
        scale = spec.scale

    bucket: list[tuple[str, Tensor]] = []
    bucket_bytes = 0

    def push(name: str, tensor: Tensor) -> list[tuple[str, Tensor]] | None:
        nonlocal bucket, bucket_bytes
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        bucket.append((name, tensor))
        bucket_bytes += tensor.numel() * tensor.element_size()
        if target_bucket_bytes > 0 and bucket_bytes >= target_bucket_bytes:
            ready = bucket
            bucket = []
            bucket_bytes = 0
            return ready
        return None

    # 1. Dense LoRALinear adapters (round-robin ownership by decoder layer).
    for path, layer in layers.items():
        adapter = layer.adapter_for_slot(slot)
        active_rank = adapter.rank
        if active_rank <= 0:
            continue
        owner = _dense_owner(path, world_size)
        for key in ("lora_A", "lora_B"):
            raw = getattr(adapter, key).weight.detach()
            if isinstance(raw, DTensor):
                full = raw.full_tensor()
                if owner != rank:
                    del full
                    continue
                param = full
            else:
                if owner != rank:
                    continue
                param = raw
            val = _logical_view(f"{path}.{key}.weight", param, active_rank, 1)
            if key == "lora_B" and scale != 1.0:
                val = val / scale
            val = val.to(dtype=dtype)
            if (ready := push(f"{path}.{key}.weight", val)) is not None:
                yield ready

    # 2. Routed ExpertLoRA adapters (native 2D shared outer + local inner).
    for path, expert_lora in experts.items():
        bank_path = path.removesuffix(".expert_lora")
        factors = expert_lora.adapter_for_slot(slot)
        active_rank = factors.rank
        if active_rank <= 0:
            continue
        bank = banks.get(bank_path)
        start, stop = (
            bank.expert_range if bank is not None else (0, factors.up_B.size(0))
        )
        local_count = stop - start

        # Shared outer factors (replicated across EP): emitted by owning layer rank only.
        if _dense_owner(bank_path, world_size) == rank:
            shared_specs: list[tuple[str, str, Tensor]] = []
            if factors.gated:
                shared_specs.append(("gate_proj", "lora_A", factors.gate_A))
            shared_specs.append(("up_proj", "lora_A", factors.up_A))
            shared_specs.append(("down_proj", "lora_B", factors.down_B))
            for proj, factor_key, param in shared_specs:
                key = f"{bank_path}.{proj}.{factor_key}.weight"
                val = _logical_view(key, param.detach(), active_rank, 1)
                if factor_key == "lora_B" and scale != 1.0:
                    val = val / scale
                val = val.to(dtype=dtype)
                if (ready := push(key, val)) is not None:
                    yield ready

        # Per-expert inner factors (EP-sharded on [start, stop)): zero EP all_gather.
        owned_local = [i for i in range(local_count) if i % ep_peers == ep_peer_idx]
        if not owned_local:
            continue
        inner_specs: list[tuple[str, str, Tensor]] = []
        if factors.gated:
            inner_specs.append(("gate_proj", "lora_B", factors.gate_B))
        inner_specs.append(("up_proj", "lora_B", factors.up_B))
        inner_specs.append(("down_proj", "lora_A", factors.down_A))

        if emit_per_expert:
            idx_t = torch.tensor(owned_local, device=factors.up_B.device)
            for proj, factor_key, param in inner_specs:
                dummy_key = f"{bank_path}.{proj}.{factor_key}.weight"
                val = _logical_view(dummy_key, param.detach(), active_rank, local_count)
                sliced = val.index_select(0, idx_t)
                if factor_key == "lora_B" and scale != 1.0:
                    sliced = sliced / scale
                sliced = sliced.to(dtype=dtype).contiguous()
                for k, i in enumerate(owned_local):
                    e = start + i
                    key = f"{bank_path}.{e}.{proj}.{factor_key}.weight"
                    if (ready := push(key, sliced[k])) is not None:
                        yield ready
                del sliced
        else:
            for proj, factor_key, param in inner_specs:
                key = f"{bank_path}.{proj}.{factor_key}.weight"
                val = _logical_view(key, param.detach(), active_rank, local_count)
                if factor_key == "lora_B" and scale != 1.0:
                    val = val / scale
                val = val.to(dtype=dtype)
                if (ready := push(key, val)) is not None:
                    yield ready

    if bucket:
        yield bucket
