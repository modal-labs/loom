"""Shared training setup, warmup and step metrics."""

from __future__ import annotations

import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from .engine import (
    Microbatch,
    StepResult,
    _invalid_adapter_slots,
    balances_causal_shards,
    context_shard_widths,
    train_step,
)
from .flops import FlopBatch, FlopCount, require_flop_count
from .hardware import require_training_gpu
from .kernels.attention import AttentionBackend
from .kernels.attention.cp_layout import aligned_document_lengths
from .layers.lora_config import LoRAConfig
from .numerics import DType, ParameterNumerics, UnrepresentedDType
from .parallelism import ExpertParallel, Parallelism, default_ep_backend, expert_shards


class ActivationCheckpointing(StrEnum):
    """Recompute the whole layer or save gate/up for selective SwiGLU replay."""

    LAYER = "layer"
    PREACT_BF16 = "preact_bf16"
    PREACT_MXFP8 = "preact_mxfp8"

    @property
    def preactivation(self) -> DType | None:
        if self is ActivationCheckpointing.LAYER:
            return None
        return (
            DType.MXFP8 if self is ActivationCheckpointing.PREACT_MXFP8 else DType.BF16
        )


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    """Execution settings shared by policy, reference and standalone training."""

    parallelism: Parallelism = Parallelism()
    microbatch_tokens: int | None = None
    attention: AttentionBackend = AttentionBackend.AUTO
    experts: str = "auto"
    expert_compute: DType = DType.BF16
    expert_grad_rounding: str = "stochastic"
    ep_backend: str | None = None
    activation_checkpointing: ActivationCheckpointing | None = (
        ActivationCheckpointing.PREACT_MXFP8
    )
    fuse_dense: bool = False
    head_backend: str = "eager"
    head_chunk_size: int | None = None
    fsdp_all_gather: str = "native"
    fsdp_reduce_scatter: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "attention", AttentionBackend(self.attention))
        if self.microbatch_tokens is not None and self.microbatch_tokens < 1:
            raise ValueError("microbatch_tokens must be positive")
        if self.activation_checkpointing is not None:
            object.__setattr__(
                self,
                "activation_checkpointing",
                ActivationCheckpointing(self.activation_checkpointing),
            )
        if self.head_chunk_size is not None and self.head_chunk_size < 0:
            raise ValueError("head_chunk_size must be nonnegative")
        if self.head_backend not in {"eager", "fused", "combined", "quack"}:
            raise ValueError(f"unknown output head backend {self.head_backend!r}")


def prepare_model(
    model: nn.Module,
    config: TrainingConfig,
    *,
    expert_parallel: ExpertParallel | None = None,
) -> str | None:
    """Install model kernels and partition the experts before FSDP or optimizer setup.

    A host runtime can supply its existing EP group and reserve peer memory
    later when it knows the actual microbatch size.
    """
    layout = config.parallelism
    layout.validate_runtime(dist.get_world_size() if dist.is_initialized() else 1)
    backend = config.ep_backend or default_ep_backend(layout.ep)
    if config.ep_backend is None:
        # Expert kernel selection needs the resolved transport, including when
        # the host runtime supplies the EP group and defers workspace sizing.
        config = replace(config, ep_backend=backend)
    if config.head_backend != "eager":
        head = getattr(model, "lm_head", None)
        if head is None or not config.head_chunk_size:
            raise ValueError(
                "accelerated output heads require lm_head and positive head_chunk_size"
            )
        if config.head_backend == "fused" and (
            not isinstance(head, nn.Linear) or head.weight.requires_grad
        ):
            raise ValueError(
                "--head-backend fused requires a frozen linear output head"
            )
        if config.head_backend == "combined":
            from .layers import LoRALinear

            if not isinstance(head, LoRALinear):
                raise ValueError("combined head requires a LoRA output projection")
        head.loom_head_backend = config.head_backend

    configure = getattr(model, "configure_training", None)
    if configure is not None:
        configure(config)
    elif (
        config.activation_checkpointing is ActivationCheckpointing.LAYER
        or config.fuse_dense
        or config.experts not in ("auto", "eager")
        or config.expert_compute != DType.BF16
    ):
        raise ValueError(
            "model must implement configure_training() for these execution settings"
        )
    if layout.cp > 1:
        if not getattr(model, "supports_context_parallel", False):
            raise ValueError("model does not support context parallelism")
        configure_cp = getattr(model, "configure_context_parallel", None)
        if configure_cp is None and config.attention != AttentionBackend.AUTO:
            raise ValueError(
                "custom model must implement configure_context_parallel() to select a CP attention backend"
            )
        if configure_cp is not None and not getattr(
            model, "cp_attention_backend", None
        ):
            if config.attention == AttentionBackend.AUTO:
                configure_cp()
            else:
                configure_cp(backend=config.attention)

    tokens = config.microbatch_tokens
    if backend != "torch" and tokens is None and expert_parallel is None:
        raise ValueError("peer training requires microbatch_tokens per context group")
    ep_backend = layout.configure_experts(
        model,
        backend=backend,
        tokens_per_rank=(tokens + layout.cp - 1) // layout.cp
        if tokens is not None and backend != "torch"
        else None,
        expert_parallel=expert_parallel,
    )
    return ep_backend


@dataclass
class PreparedTraining:
    """The wrapped model and optimizer use the same topology and parameter groups."""

    model: nn.Module
    optimizer: torch.optim.AdamW
    context_group: dist.ProcessGroup | None
    head_chunk_size: int | None
    ep_backend: str | None
    policies: dict[str, ParameterNumerics] | None
    numerics_unavailable: str | None

    def add_adapter(
        self, config: LoRAConfig, *, adapter_slot: int = 0, seed: int = 0
    ) -> None:
        """Initialize a vacant index on every rank between steps."""
        from .adapters import AdapterSlot

        AdapterSlot(self.model, adapter_slot).initialize(
            config, self.optimizer, seed=seed
        )

    def remove_adapter(self, *, adapter_slot: int = 0) -> None:
        """Clear one adapter and its optimizer state, retaining the reserved capacity."""
        from .adapters import AdapterSlot

        slot = AdapterSlot(self.model, adapter_slot)
        if slot.config is None:
            raise ValueError(f"Adapter slot {adapter_slot} is already unloaded")
        slot.reset(None, self.optimizer)

    def load_adapter(self, directory: str | Path, *, adapter_slot: int = 0) -> None:
        """Load a weight snapshot into one index and start with fresh AdamW state."""
        from .checkpoint import load_adapter

        load_adapter(
            self.model, directory, adapter_slot=adapter_slot, optimizer=self.optimizer
        )

    def save_adapter(self, directory: str | Path, *, adapter_slot: int = 0) -> None:
        """Export one adapter on rank zero. All training ranks call together."""
        from .checkpoint import save_adapter

        if not dist.is_initialized():
            save_adapter(self.model, directory, adapter_slot=adapter_slot)
            return
        # EP owners gather expert factors. Replicas already hold identical weights.
        success = torch.zeros(
            (), dtype=torch.int32, device=next(self.model.parameters()).device
        )
        try:
            if dist.get_rank() == 0 or getattr(self.model, "expert_parallel", None):
                save_adapter(self.model, directory, adapter_slot=adapter_slot)
            success.fill_(1)
        finally:
            dist.broadcast(success, src=0)
        if not success.item():
            raise RuntimeError("Rank zero failed to export the adapter")

    def step(self, microbatches: Sequence[Microbatch]) -> StepResult:
        return train_step(
            self.model,
            self.optimizer,
            microbatches,
            head_chunk_size=self.head_chunk_size,
            context_group=self.context_group,
        )

    def warmup(self, microbatches: Sequence[Microbatch]) -> None:
        """Compile the actual training path while preserving weights and optimizer state."""
        with temporary_update(self.model, self.optimizer) as scratch:
            train_step(
                self.model,
                scratch,
                microbatches,
                head_chunk_size=self.head_chunk_size,
                context_group=self.context_group,
            )


@contextmanager
def prepare_training(
    model: nn.Module,
    config: TrainingConfig = TrainingConfig(),
    *,
    lr: float,
    broadcast_buffers: bool = True,
) -> Generator[PreparedTraining]:
    """Prepare an unwrapped model once, then release peer memory after its last step."""
    from .parameter_policy import configure_fsdp_transport

    require_flop_count(model)
    layout = config.parallelism
    device = next(model.parameters()).device
    if device.type == "cuda":
        require_training_gpu(device)
    backend = prepare_model(model, config)
    context_group = layout.create_context_group()
    unavailable = None
    try:
        policies = configure_fsdp_transport(
            model,
            layout,
            all_gather=config.fsdp_all_gather,
            reduce_scatter=config.fsdp_reduce_scatter,
        )
    except UnrepresentedDType as error:
        if layout.fsdp > 1:
            raise
        # A custom provider can own formats Loom does not model.
        policies, unavailable = None, str(error)
    runner, optimizer = training_optimizer(
        model, device, lr, parallelism=layout, broadcast_buffers=broadcast_buffers
    )
    yield PreparedTraining(
        runner,
        optimizer,
        context_group,
        config.head_chunk_size,
        backend,
        policies,
        unavailable,
    )
    # Closing peer mappings requires a barrier. On a rank-local failure, let
    # torchrun stop the workers instead of waiting for peers in another collective.
    close = getattr(model, "close_expert_parallel", None)
    if layout.ep > 1 and close is not None:
        close()


@contextmanager
def training_device(*, blackwell_only: bool = False) -> Generator[torch.device]:
    """Bind this worker to its device and initialize the torchrun process group."""
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    family = require_training_gpu(device)
    if blackwell_only and family != "blackwell":
        raise ValueError(
            "CuTe experts and native block-scaled compute require Blackwell"
        )
    torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        # Peer workspaces register symmetric memory before the first collective.
        # Eager NCCL initialization binds the communicator to this worker's GPU.
        dist.init_process_group("nccl", device_id=device)
    yield device
    # On worker failure torchrun terminates peers, including those inside collectives.
    if dist.is_initialized():
        dist.destroy_process_group()


def training_optimizer(
    model: nn.Module,
    device: torch.device,
    lr: float,
    *,
    broadcast_buffers: bool = True,
    parallelism: Parallelism | None = None,
) -> tuple[nn.Module, torch.optim.AdamW]:
    """Wrap the model for training, keeping AdamW masters and moments in FP32."""
    from .fsdp import local_parameters
    from .optimizer.adam import MasterAdamW

    runner = model
    configured = getattr(model, "loom_parallelism", None)
    layout = (
        parallelism or configured or getattr(model, "_fsdp_wire_layout", Parallelism())
    )
    if layout != getattr(model, "_fsdp_wire_layout", layout):
        raise ValueError("optimizer parallelism differs from the FSDP wire layout")
    if configured is not None and layout != configured:
        raise ValueError("optimizer parallelism differs from the model's FSDP mesh")
    if layout.fsdp > 1:
        if configured is None:
            layout.configure_fsdp(model)
    elif (
        dist.is_initialized()
        and dist.get_world_size() > 1
        and getattr(model, "expert_parallel", None) is None
    ):
        from .block_scaled_tensor import prepare_block_scaled_ddp

        prepare_block_scaled_ddp(model)
        runner = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=broadcast_buffers,
            gradient_as_bucket_view=True,
            find_unused_parameters=getattr(model, "ddp_find_unused_parameters", False),
        )
    # Fused AdamW cannot mix DTensors and ordinary tensors in one call.
    # Keep the same split when saving or loading at a different FSDP degree.
    local = local_parameters(model, layout)
    owners = (
        expert_shards(model)
        if getattr(model, "expert_parallel", None) is not None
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
    optimizer_cls = (
        MasterAdamW
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in params)
        else torch.optim.AdamW
    )
    optimizer = optimizer_cls(groups, lr=lr, fused=device.type == "cuda", foreach=False)
    return runner, optimizer


@contextmanager
def temporary_update(
    runner: nn.Module, optimizer: torch.optim.AdamW
) -> Generator[torch.optim.AdamW]:
    """Isolate a warmup or trace replay from the adapter, AdamW and RNG state."""
    model = runner.module if isinstance(runner, DistributedDataParallel) else runner
    cursors = [
        (rng, rng.state_dict())
        for name in ("rounding_rng", "fsdp_rounding_rng")
        if (rng := getattr(model, name, None)) is not None
    ]
    params = [
        p.detach().to_local() if isinstance(p, DTensor) else p.detach()
        for group in optimizer.param_groups
        for p in group["params"]
    ]
    saved = [p.detach().clone() for p in params]
    # Keep warmup on the same optimizer path, including any FP32 masters.
    scratch = type(optimizer)([dict(group) for group in optimizer.param_groups])
    if optimizer.state:
        scratch.load_state_dict(deepcopy(optimizer.state_dict()))
    device = params[0].device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        try:
            yield scratch
        finally:
            scratch.zero_grad(set_to_none=True)
            scratch.state.clear()
            with torch.no_grad():
                torch._foreach_copy_(params, saved)
            for rng, cursor in cursors:
                rng.load_state_dict(cursor)


def batch_flop_count(
    model: nn.Module,
    lengths: Sequence[int],
    *,
    adapter_slots: Sequence[int] | None = None,
) -> FlopCount:
    """Resolve document routing once, before calling the model's pure estimator."""
    flop_count = require_flop_count(model)
    adapters: tuple[LoRAConfig | None, ...] = getattr(model, "lora_adapters", ())
    slots = adapter_slots if adapter_slots is not None else (0,) * len(lengths)
    groups: dict[LoRAConfig | None, list[int]] = {}
    for length, slot in zip(lengths, slots, strict=True):
        if not 0 <= slot < max(1, len(adapters)):
            raise ValueError("Invalid adapter slot for FLOP accounting")
        config = adapters[slot] if adapters else None
        if adapters and config is None:
            raise ValueError(f"LoRA adapter slot {slot} is unloaded")
        if length == 0:  # An entirely padded document contributes no useful work.
            continue
        groups.setdefault(config, []).append(length)

    count = FlopCount()
    for config, docs in groups.items():
        part = flop_count(FlopBatch(lengths=tuple(docs), lora=config))
        if not isinstance(part, FlopCount):
            raise TypeError("flop_count(batch) must return a FlopCount")
        count += part
    return count


def step_utilization(
    model: nn.Module,
    batches: Sequence[Microbatch],
    layout: Parallelism,
    elapsed_ms: float,
    peak_tflops: float | None,
) -> dict[str, int | float | None]:
    """Global SFT model work at true and padded document lengths over the slowest rank's step."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = batches[0].input_ids.device
    useful, physical, slots = [], [], []
    real_work = padded_work = 0
    unavailable = False
    configs = getattr(model, "lora_adapters", ())
    invalid = _invalid_adapter_slots(batches, configs) if configs else False
    if rank % layout.cp == 0:
        # CP peers share documents. EP places their experts on the same mesh.
        zigzag = balances_causal_shards(model) and layout.cp > 1
        for batch in batches:
            if batch.packed is None:
                rows, width = batch.input_ids.shape
                useful.extend([width] * rows)
                widths = (sum(context_shard_widths(width, layout.cp, zigzag)),) * rows
            else:
                useful.extend(batch.packed.real_lengths)
                widths = batch.packed.physical_lengths
                if zigzag:
                    widths = aligned_document_lengths(widths, 2 * layout.cp)
                elif sum(widths) < layout.cp:
                    widths = (*widths[:-1], widths[-1] + layout.cp - sum(widths))
            physical.extend(widths)
            for first, last in batch._slot_bounds or ((0, 0),) * len(widths):
                slots.append(first)
                # Splitting a document at an adapter boundary would drop
                # attention pairs across that boundary.
                if first != last:
                    unavailable |= len(set(configs[first : last + 1]) - {None}) != 1
        if not unavailable and invalid is not True:
            real_work = batch_flop_count(model, useful, adapter_slots=slots).total
            padded_work = batch_flop_count(model, physical, adapter_slots=slots).total
    # Coordinate invalid routes as well as unavailable estimates across ranks.
    work = [sum(useful), real_work, sum(physical), padded_work, int(unavailable), 0]
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    if dist.is_initialized():
        counts = torch.tensor(work, device=device, dtype=torch.int64)
        counts[-1] = invalid
        maxima = torch.tensor(
            [elapsed_ms, peak_bytes], device=device, dtype=torch.float64
        )
        dist.all_reduce(counts)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        work = counts.tolist()
        elapsed_ms, peak_bytes = maxima.tolist()
        invalid = work[-1]
    if invalid:
        raise ValueError(
            "FLOP accounting references an invalid or unloaded LoRA adapter slot"
        )
    tokens, unpadded, padded_tokens, padded, missing, _ = work
    capacity = (
        peak_tflops * elapsed_ms * 1e9
        if peak_tflops and elapsed_ms > 0 and not missing
        else None
    )
    return {
        "total_ms": elapsed_ms,
        "peak_allocated_bytes": int(peak_bytes) if device.type == "cuda" else None,
        "physical_tokens": padded_tokens,
        "unpadded_tokens": tokens,
        "model_flops_unpadded": None if missing else unpadded,
        "model_flops_padded": None if missing else padded,
        "dense_bf16_peak_tflops": peak_tflops,
        "mfu_unpadded_percent": 100 * unpadded / capacity if capacity else None,
        "mfu_padded_percent": 100 * padded / capacity if capacity else None,
    }
