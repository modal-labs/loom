"""Training setup, microbatch execution and optimizer updates."""

from __future__ import annotations

import atexit
import math
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from .engine import (
    Microbatch,
    StepMetrics,
    _count_targets,
    _deterministic_training,
    _document_routing,
    _invalid_adapter_slots,
    _lora_batch,
    _moe_replay,
    _reduce_and_clip,
    _training_group,
    _validate_inputs,
    prepare_microbatch,
)
from .flops import FlopBatch, FlopCount, require_flop_count
from .hardware import require_training_gpu, training_gpu_family
from .kernels.attention.cp.layout import aligned_document_lengths
from .layers.adapter_routing import AdapterRouting
from .layers.lora_config import LoRAConfig
from .loss import ChunkLossFn, MicrobatchResult, microbatch_loss, restore_result
from .numerics import DType, ParameterNumerics, UnrepresentedDType
from .optimizer._config import AdamWConfig, MuonAdamWConfig, validate_offload_fraction
from .optimizer.adam import AdamW
from .parallelism import (
    ExpertParallel,
    Parallelism,
    SupportsContextParallel,
    expert_shards,
)

if TYPE_CHECKING:
    from .async_checkpoint import AdapterSave, AdapterWriter
    from .checkpoint import LoRASnapshot

DEFAULT_MICROBATCH_TOKENS = 1 << 16
DEFAULT_HEAD_CHUNK_SIZE = 4096
DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS = 16_384


class LossReduction(StrEnum):
    """How `Trainer.optim_step` combines gradients across microbatches and ranks."""

    MEAN = "mean"
    SUM = "sum"
    RANK_MEAN = "rank_mean"


class ActivationCheckpointing(StrEnum):
    """Recompute the whole layer or save gate/up for selective SwiGLU replay."""

    LAYER = "layer"
    LAYER_OFFLOAD = "layer_offload"
    PREACT_BF16 = "preact_bf16"
    PREACT_MXFP8 = "preact_mxfp8"

    @property
    def whole_layer(self) -> bool:
        return self in (
            ActivationCheckpointing.LAYER,
            ActivationCheckpointing.LAYER_OFFLOAD,
        )

    @property
    def preactivation(self) -> DType | None:
        if self.whole_layer:
            return None
        return (
            DType.MXFP8 if self is ActivationCheckpointing.PREACT_MXFP8 else DType.BF16
        )


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    """Execution settings shared by policy, reference and standalone training.

    `head_chunk_size` limits the number of input positions projected to the
    vocabulary at once. Leave it unset for the model default or use zero
    to process every local position in one chunk.

    FSDP and ZeRO-1 gather compute weights in their stored dtype.
    fsdp_reduce_scatter controls gradient communication only.
    """

    parallelism: Parallelism = Parallelism()
    microbatch_tokens: int | None = DEFAULT_MICROBATCH_TOKENS
    training_precision: DType = DType.BF16
    expert_grad_rounding: str = "stochastic"
    moe_cuda_graph_max_tokens: int = DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS
    activation_checkpointing: ActivationCheckpointing | None = (
        ActivationCheckpointing.PREACT_MXFP8
    )
    optimizer: AdamWConfig | MuonAdamWConfig = AdamWConfig()
    offload_optimizer_state: float = 0.0
    head_chunk_size: int | None = None
    fsdp_reduce_scatter: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "training_precision", DType(self.training_precision))
        if self.training_precision not in (DType.BF16, DType.MXFP8):
            raise ValueError("training_precision must be bf16 or mxfp8")
        if (
            self.training_precision == DType.MXFP8
            and self.expert_grad_rounding != "stochastic"
        ):
            raise ValueError("MXFP8 training uses stochastic rounding")
        if not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)):
            raise TypeError("optimizer must be AdamWConfig() or MuonAdamWConfig()")
        if self.microbatch_tokens is not None and self.microbatch_tokens < 1:
            raise ValueError("microbatch_tokens must be positive")
        object.__setattr__(
            self,
            "offload_optimizer_state",
            validate_offload_fraction(self.offload_optimizer_state),
        )
        if self.activation_checkpointing is not None:
            object.__setattr__(
                self,
                "activation_checkpointing",
                ActivationCheckpointing(self.activation_checkpointing),
            )
        if self.moe_cuda_graph_max_tokens < 0:
            raise ValueError("moe_cuda_graph_max_tokens must be nonnegative")
        if self.head_chunk_size is not None and self.head_chunk_size < 0:
            raise ValueError("head_chunk_size must be nonnegative")


def prepare_model(
    model: nn.Module,
    config: TrainingConfig,
    *,
    expert_parallel: ExpertParallel | None = None,
) -> None:
    """Install model kernels and partition the experts before FSDP or optimizer setup.

    A host runtime can supply its existing EP group and reserve peer memory
    later when it knows the actual microbatch size.
    """
    layout = config.parallelism
    layout.validate_runtime(dist.get_world_size() if dist.is_initialized() else 1)
    mxfp8 = config.training_precision == DType.MXFP8
    if mxfp8 or getattr(model, "mxfp8_training", False):
        from .models.mxfp8 import configure_mxfp8_training

        configure_mxfp8_training(model, enabled=mxfp8)
    configure = getattr(model, "configure_training", None)
    if configure is not None:
        configure(config)
    elif (
        config.activation_checkpointing is not None
        and config.activation_checkpointing.whole_layer
    ):
        raise ValueError(
            "model must implement configure_training() for these execution settings"
        )
    if layout.cp > 1:
        from .models.base import Model

        if isinstance(model, SupportsContextParallel):
            model.configure_context_parallel()
        elif not isinstance(model, Model):
            raise ValueError("model does not support context parallelism")

    tokens = config.microbatch_tokens
    if layout.ep > 1 and tokens is None and expert_parallel is None:
        raise ValueError("peer training requires microbatch_tokens per context group")
    layout.configure_experts(
        model,
        tokens_per_rank=(tokens + layout.cp - 1) // layout.cp
        if tokens is not None
        else None,
        expert_parallel=expert_parallel,
    )
    if hasattr(model, "configure_expert_parallel"):
        _prepare_moe_graphs(model, config)


def _prepare_moe_graphs(model: nn.Module, config: TrainingConfig) -> None:
    from .models.moe import RoutedModel

    limit = config.moe_cuda_graph_max_tokens
    if (
        not limit
        or not isinstance(model, RoutedModel)
        or training_gpu_family(next(model.parameters()).device) is None
    ):
        return
    from .layers.moe_graphs import MoEGraphs

    # A host runtime like Miles can supply its workspace lazily.
    if config.microbatch_tokens is not None:
        cp = config.parallelism.cp
        limit = min(limit, (config.microbatch_tokens + cp - 1) // cp)
    policy = config.activation_checkpointing
    model._moe_graphs = MoEGraphs(
        limit,
        variable=model.num_adapters > 1 or model.max_lora_rank is not None,
        recompute=bool(policy and policy.whole_layer),
        sharded=config.parallelism.efsdp > 1,
    )


def _warmup_moe_graphs(model: nn.Module) -> None:
    """Discover the actual expert calls after sharding, before serving batches."""
    from .adapters import set_adapter_layout
    from .models.moe import RoutedModel

    if not isinstance(model, RoutedModel) or not model.training:
        return
    graphs = model._moe_graphs
    if graphs is None or graphs.buckets:
        return
    if model.expert_parallel is not None:
        # Host runtimes can defer workspace allocation until the first forward.
        model.reserve_peer_workspace(graphs.max_tokens)
    device = next(model.parameters()).device
    # Only the expert calls are captured. Run a short local document on each
    # rank, through the normal FSDP hooks and any repeated decoder layers.
    n = min(128, graphs.max_tokens, model.max_seq_len)
    ids = torch.arange(n, device=device).remainder_(model.vocab_size)[None]
    layout = model.lora_adapters
    vacant = bool(layout) and layout[0] is None
    grads = [(p, p.grad) for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    try:
        if vacant:
            # Use the reserved shapes without initializing a real adapter.
            set_adapter_layout(model, (model.max_lora_config, *layout[1:]))
        with (
            torch.random.fork_rng(devices=[device]),
            torch.enable_grad(),
            _deterministic_training(),
            graphs.activate(),
        ):
            model(ids).sum().backward()
    finally:
        model.zero_grad(set_to_none=True)
        for p, grad in grads:
            p.grad = grad
        if vacant:
            set_adapter_layout(model, layout)


class Trainer:
    """Handles the lifecycle of a training run.

    Each call to `forward_backward(batch)` computes the loss for one microbatch
    and accumulates gradients. After one or more microbatches, `optim_step()`
    updates the weights and clears the accumulated gradients.

        with Trainer(model) as trainer:
            for batch in local_batches:
                trainer.forward_backward(batch)
            trainer.optim_step()

    For multi-LoRA training, `optim_step(slot=i)` updates only adapter `i`.
    The other adapters keep their gradients so each can train on its own schedule.

    Supported loss reductions:

    - `MEAN` (default) divides the summed gradients by the number of valid
      targets across all ranks, separately for each adapter.
    - `SUM` keeps the summed gradients. Use it when calling `backward()` directly.
    - `RANK_MEAN` averages gradients across ranks, counting idle ranks as zero.
      Use it with a custom loss that normalizes each rank's contribution.

    Independent data-parallel replicas can process different numbers of
    microbatches. This is useful in multi-tenant training when one replica
    has several requests and another has none. Every rank must still call
    `optim_step` for the same slots, even when `local_batches` is empty.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig = TrainingConfig(),
        *,
        lr: float = 1e-3,
        broadcast_buffers: bool = True,
        loss_reduction: LossReduction = LossReduction.MEAN,
    ) -> None:
        """Set up training when entering the context.

        In multi-GPU runs, the trainer reuses the process group or creates
        one for the lifetime of the process. Later trainers must use the
        same `num_gpus`.

        Replicas start with rank 0's weights. `broadcast_buffers=True` also
        copies its buffers once. The model handles later buffer updates.
        EP and FSDP ranks keep their initial weights and buffers.
        """
        self.loss_reduction = LossReduction(loss_reduction)
        self.model = model
        self.config = config
        self._lr = lr
        self._broadcast_buffers = broadcast_buffers
        self._active = False
        self._group: dist.ProcessGroup | None = None
        self._optimizer: torch.optim.AdamW | None = None
        self._writer: AdapterWriter | None = None
        self.context_group: dist.ProcessGroup | None = None
        self._owns_context_group = False
        self.policies: dict[str, ParameterNumerics] | None = None
        self.numerics_unavailable: str | None = None

    def __enter__(self) -> Self:
        from .parameter_policy import configure_fsdp_transport

        if self._active or self._optimizer is not None:
            raise RuntimeError("Trainer already initialized")
        model, config = self.model, self.config
        require_flop_count(model)
        layout = config.parallelism
        device = next(model.parameters()).device
        if device.type == "cuda":
            require_training_gpu(device)
            torch.cuda.set_device(device)
        if layout.num_gpus > 1 and not dist.is_initialized():
            # A process cannot reliably rendezvous its default group twice.
            # Later contexts reuse this one.
            dist.init_process_group(
                "nccl" if device.type == "cuda" else "gloo",
                device_id=device if device.type == "cuda" else None,
            )
            atexit.register(_destroy_process_group)
        try:
            prepare_model(model, config)
            self.context_group = layout.create_context_group()
            self._owns_context_group = self.context_group is not None
            try:
                self.policies = configure_fsdp_transport(
                    model, layout, reduce_scatter=config.fsdp_reduce_scatter
                )
            except UnrepresentedDType as error:
                if layout.fsdp > 1:
                    raise
                self.numerics_unavailable = str(error)
            self.model, optimizer = training_optimizer(
                model,
                device,
                self._lr,
                parallelism=layout,
                broadcast_buffers=self._broadcast_buffers,
                optimizer=config.optimizer,
                offload_optimizer_state=config.offload_optimizer_state,
            )
            if getattr(model, "mxfp8_training", False):
                from .parameter_policy import configure_parameter_numerics

                self.policies = configure_parameter_numerics(model, parallelism=layout)
            self._bind(optimizer)
            _warmup_moe_graphs(self.model)
        except BaseException:
            self._close(failed=True)
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._close(failed=exc_type is not None)

    def _close(self, *, failed: bool) -> None:
        self._active = False
        writer, self._writer = self._writer, None
        try:
            if writer is not None:
                writer.close(failed=failed)
        finally:
            self._close_peers(failed)

    def _close_peers(self, failed: bool) -> None:
        # Closing peer mappings requires a barrier. On a worker failure let
        # torchrun stop peers instead of entering another collective, here or
        # while flushing the process group at exit.
        close = getattr(self.model, "close_expert_parallel", None)
        if failed:
            atexit.unregister(_destroy_process_group)
        else:
            if (graphs := getattr(self.model, "_moe_graphs", None)) is not None:
                graphs.close()
                delattr(self.model, "_moe_graphs")
            if self.config.parallelism.ep > 1 and close is not None:
                close()
            if self._owns_context_group and self.context_group is not None:
                dist.destroy_process_group(self.context_group)
                self.context_group = self._batch_group = None

    @classmethod
    def _from_prepared(
        cls,
        model: nn.Module,
        optimizer: torch.optim.AdamW | None,
        *,
        context_group: dist.ProcessGroup | None = None,
    ) -> Self:
        """Attach to a host runtime which owns setup, scheduling and loss scaling."""
        trainer = cls(
            model,
            TrainingConfig(head_chunk_size=0, microbatch_tokens=None),
            loss_reduction=LossReduction.RANK_MEAN,
        )
        trainer.context_group = context_group
        trainer._bind(optimizer)
        return trainer

    def _bind(self, optimizer: torch.optim.AdamW | None) -> None:
        from .adapters import parameters_by_slot

        self._group = _training_group(self.model)
        # EP and FSDP communicate across replicas during the model call.
        synchronize = (
            isinstance(self.model, FSDPModule)
            or getattr(self.model, "expert_parallel", None) is not None
        )
        self._batch_group = self._group if synchronize else self.context_group
        self._optimizer = optimizer
        self._params = (
            parameters_by_slot(self.model, optimizer) if optimizer is not None else []
        )
        self._native_slots: set[int] = set()
        self._counts = torch.zeros(
            len(self._params),
            dtype=torch.long,
            device=next(self.model.parameters()).device,
        )
        self._active = True

    @property
    def optimizer(self) -> torch.optim.AdamW:
        if not self._active or self._optimizer is None:
            raise RuntimeError(
                "An active training context with an optimizer is required"
            )
        return self._optimizer

    @property
    def moe_cuda_graph_max_tokens(self) -> int:
        """Effective per-GPU limit for a prepared model. Zero means eager."""
        graphs = getattr(self.model, "_moe_graphs", None)
        return graphs.max_tokens if graphs is not None else 0

    @property
    def head_chunk_size(self) -> int:
        """Maximum input positions per head projection on this GPU."""
        if self.config.head_chunk_size is not None:
            return self.config.head_chunk_size
        return getattr(self.model, "default_head_chunk_size", 0)

    def _prepare_batch(
        self, microbatch: Microbatch
    ) -> tuple[dict, AdapterRouting | None]:
        if not isinstance(microbatch, Microbatch):
            raise TypeError("Expected a Microbatch")
        module, cp = self.model, self.context_group
        # Sorting within one microbatch cannot change the call count.
        # Only a standalone, repacked optimizer batch needs to negotiate it.
        batch, order = microbatch, None
        if batch.adapter_slots is not None:
            from .batch_order import order_adapter_microbatches

            (batch,), (order,) = order_adapter_microbatches([microbatch])
        prepared = prepare_microbatch(
            batch,
            cp,
            pad_token_id=getattr(module, "pad_token_id", 0),
            model=module,
            order=order if batch is not microbatch else None,
        )
        _validate_inputs(
            module,
            [batch],
            self._batch_group,
            length=prepared["input_ids"].numel() * (cp.size() if cp else 1),
            cap=self.config.microbatch_tokens,
        )
        if self.config.microbatch_tokens is None:
            _reserve_peer_workspace(module, prepared["input_ids"].numel(), cp)
        return prepared, _document_routing(module, batch, prepared, cp)

    @contextmanager
    def _execution(self, microbatch: Microbatch, *, backward: bool) -> Generator[dict]:
        """Share routing, rounding and gradient accounting with host runtimes."""
        with _deterministic_training(), torch.set_grad_enabled(backward):
            batch, routing = self._prepare_batch(microbatch)
            with _moe_replay(self.model, microbatch.sr_seed):
                yield _lora_batch(batch, routing)
            if backward:
                self._counts.add_(_count_targets(batch, len(self._params)))
                if self.loss_reduction is LossReduction.SUM:
                    self._native_slots.update(microbatch._slots or (0,))

    def forward(
        self,
        microbatch: Microbatch,
        *,
        chunk_loss_fn: ChunkLossFn | None = None,
    ) -> MicrobatchResult:
        """Evaluate the same loss as `forward_backward` without accumulating gradients."""
        if not self._active:
            raise RuntimeError("Enter the Trainer context before scoring")
        return self._run(microbatch, chunk_loss_fn, backward=False)

    def forward_backward(
        self,
        microbatch: Microbatch,
        *,
        chunk_loss_fn: ChunkLossFn | None = None,
    ) -> MicrobatchResult:
        """Compute one microbatch's loss and accumulate its gradients.

        By default, Loom sums cross entropy over the valid targets. Pass
        `chunk_loss_fn(chunk)` to define a different loss. Each call receives
        a `LossChunk` with the logits and target log probabilities for up to
        `head_chunk_size` positions. Loom computes their head gradients before
        projecting the next chunk. A size of zero uses one local chunk.

        Apply `chunk.mask` and return a differentiable sum, even for a fully
        masked chunk. Averaging chunks gives extra weight to a short final
        chunk. You can also return a pair of the sum and a dictionary of
        per-position tensors on the input device. Keep the same keys, dtypes
        and trailing dimensions across chunks and context-parallel ranks.
        See `LossChunk` for weighted cross entropy and importance sampling.

        Both methods return a detached `MicrobatchResult` in input order.
        Set `Microbatch.sr_seed` to replay backward stochastic rounding.

        Context-parallel ranks process each microbatch together. All ranks
        must make matching calls when using EP or FSDP, or when the model
        or loss communicates across replicas during a microbatch.

        Independent replicas validate inputs locally. If one rejects a batch,
        others may have accumulated gradients. Coordinate a retry or call
        `zero_grad()` on all replicas before starting over.
        """
        if not self._active or self._optimizer is None:
            raise RuntimeError("forward_backward requires an active optimizer")
        if self.loss_reduction is LossReduction.RANK_MEAN and chunk_loss_fn is None:
            raise ValueError("rank_mean requires a caller-normalized chunk_loss_fn")
        return self._run(microbatch, chunk_loss_fn, backward=True)

    def _run(
        self, microbatch: Microbatch, fn: ChunkLossFn | None, *, backward: bool
    ) -> MicrobatchResult:
        with self._execution(microbatch, backward=backward) as batch:
            loss, scores, metrics = microbatch_loss(
                self.model, batch, self.head_chunk_size, fn
            )
            if backward:
                loss.backward()
        return restore_result(
            microbatch, self.context_group, batch["row_indices"], loss, scores, metrics
        )

    def _select(self, slot: int | Sequence[int] | None) -> tuple[int, ...]:
        if slot is None:
            return tuple(range(len(self._params)))
        slots = (slot,) if isinstance(slot, int) else tuple(slot)
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("Expected one or more distinct adapter slots")
        for i in slots:
            if type(i) is not int or not 0 <= i < len(self._params):
                raise ValueError(f"Invalid adapter slot {i}")
        return slots

    def zero_grad(self, *, slot: int | Sequence[int] | None = None) -> None:
        """Discard accumulated gradients and target counts for selected slots."""
        if slot is None:
            self.optimizer.zero_grad(set_to_none=True)
            self._counts.zero_()
            self._native_slots.clear()
            return
        for i in self._select(slot):
            for p in self._params[i]:
                p.grad = None
            self._reset_counts(i)

    def _reset_counts(self, slot: int) -> None:
        self._counts[slot] = 0
        self._native_slots.discard(slot)

    def _step_scales(self, selected: tuple[int, ...]) -> dict[int, float]:
        """Agree on the slot set and visit it in the same order on every rank."""
        world = 1
        if self._group is not None or self.loss_reduction is LossReduction.SUM:
            # A fixed shape prevents a collective mismatch even when another
            # rank requested different slots or rejected its arguments.
            chosen = set(selected)
            slots = range(len(self._params))
            flags = [[i in chosen for i in slots]]
            if self.loss_reduction is LossReduction.SUM:
                # A fully masked native slot can materialize zero gradients
                # even on a peer that saw no documents for that slot.
                flags.append([i in self._native_slots for i in slots])
                flags.append(
                    [
                        i in chosen and any(p.grad is not None for p in self._params[i])
                        for i in slots
                    ]
                )
            counts = torch.cat((self._counts[None], self._counts.new_tensor(flags)))
            if self._group is not None:
                world = dist.get_world_size(self._group)
                dist.all_reduce(counts, group=self._group)
            targets, votes, *activity = counts.tolist()
            if selected and any(v not in (0, world) for v in votes):
                raise ValueError("Inconsistent adapter selections across ranks")
            if self.loss_reduction is LossReduction.SUM:
                # Undo world averaging before clipping. External backward
                # has no target counts, so use gradient presence instead.
                native, gradients = activity
                return {
                    i: float(world)
                    for i in sorted(selected)
                    if (targets[i] if native[i] else gradients[i])
                }
        else:
            targets = self._counts.tolist()
        active = [i for i in sorted(selected) if targets[i]]
        if self.loss_reduction is LossReduction.RANK_MEAN:
            return dict.fromkeys(active, 1.0)
        return {i: world / targets[i] for i in active}

    @_deterministic_training()
    def optim_step(
        self,
        *,
        slot: int | Sequence[int] | None = None,
        lr: float | None = None,
        betas: tuple[float, float] | None = None,
        eps: float | None = None,
        weight_decay: float | None = None,
        max_grad_norm: float = 0.0,
    ) -> StepMetrics:
        """Normalize and clip each selected slot independently, then clear only those gradients.

        All ranks, including idle replicas, must request the same update.
        For ZeRO-1 stochastic rounding, each active rank keeps the seed from
        its last `forward_backward` call. Idle ranks use the seed from the
        lowest-numbered rank with local gradients.

        Supplied AdamW settings apply to this update only. Omitting slot selects
        all adapters. The reported norm combines finite updates before clipping.
        updated_slots excludes slots with no valid targets across all ranks.
        Nonfinite slots are skipped and listed in the result. If every computed
        norm is nonfinite, raise FloatingPointError without taking an Adam step.
        Rejected arguments leave gradients pending. Otherwise selected gradients
        are cleared even on failure.
        """
        from .adapters import scaled_factors

        optimizer = self.optimizer
        selected: tuple[int, ...] = ()
        try:
            if lr is not None and (not math.isfinite(lr) or lr < 0):
                raise ValueError("Learning rate must be finite and nonnegative")
            if betas is not None and (
                len(betas) != 2 or not all(0 <= beta < 1 for beta in betas)
            ):
                raise ValueError("Adam betas must be two values in [0, 1)")
            # A reserved row has no gradient, and Adam divides zero by epsilon there.
            if eps is not None and not (math.isfinite(eps) and eps > 0):
                raise ValueError("Epsilon must be finite and positive")
            if weight_decay is not None and (
                not math.isfinite(weight_decay) or weight_decay < 0
            ):
                raise ValueError("Weight decay must be finite and nonnegative")
            if not math.isfinite(max_grad_norm) or max_grad_norm < 0:
                raise ValueError("max_grad_norm must be finite and nonnegative")
            selected = self._select(slot)
        finally:
            # A rejected request votes for no slots in the same collective.
            active = self._step_scales(selected)
        if self._writer is not None:
            self._writer.fence(selected)

        settings = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        settings = {k: v for k, v in settings.items() if v is not None}
        held: list[tuple[nn.Parameter, Tensor]] = []
        saved = [{k: g[k] for k in settings} for g in optimizer.param_groups]
        scaled = scaled_factors(self.model)
        try:
            if scaled:
                # Restore each selected B gradient before reduction and clipping.
                for i in active:
                    for p in self._params[i]:
                        if (grad := p.grad) is not None and p in scaled:
                            local = (
                                grad.to_local() if isinstance(grad, DTensor) else grad
                            )
                            local.mul_(scaled[p])
            norms = _reduce_and_clip(
                self.model, optimizer, self._params, active, max_grad_norm=max_grad_norm
            )
            metrics = StepMetrics.from_slot_norms(norms)
            for i in metrics.skipped_slots:
                del active[i]

            # The optimizer skips leaves with grad=None, including weight decay and the
            # step counter. Keep the same optimizer groups for schedulers and DCP.
            held = [
                (p, p.grad)
                for i, params in enumerate(self._params)
                if i not in active
                for p in params
                if p.grad is not None
            ]
            for p, _ in held:
                p.grad = None
            for group in optimizer.param_groups:
                group.update(settings)
            if active and scaled:
                _step_by_scale(optimizer, scaled)
            elif active:
                optimizer.step()
        finally:
            if isinstance(optimizer, AdamW):
                # A nonfinite norm can abort before step consumes the scale.
                optimizer.gradient_multiplier = None
            for p, grad in held:
                p.grad = grad
            for group, previous in zip(optimizer.param_groups, saved, strict=True):
                group.update(previous)
            # Normalization and clipping are in place. After a failure the
            # caller must accumulate these adapters again.
            self.zero_grad(slot=slot)
        return metrics

    def add_adapter(self, config: LoRAConfig, *, slot: int = 0, seed: int = 0) -> None:
        """Initialize a vacant index on every rank between steps."""
        from .adapters import AdapterSlot, agree_on_adapter

        if self._group is not None:
            agree_on_adapter(self._counts.device, (slot, config, seed), "add")
        if self._writer is not None:
            self._writer.fence((slot,))
        AdapterSlot(self.model, slot).initialize(config, self.optimizer, seed=seed)
        self._reset_counts(slot)

    def remove_adapter(self, *, slot: int = 0) -> None:
        """Clear one adapter and its optimizer state, retaining the reserved capacity."""
        from .adapters import AdapterSlot, agree_on_adapter

        if self._group is not None:
            agree_on_adapter(self._counts.device, (slot,), "remove")
        adapter = AdapterSlot(self.model, slot)
        if adapter.config is None:
            raise ValueError(f"Adapter slot {slot} is already unloaded")
        if self._writer is not None:
            self._writer.fence((slot,))
        adapter.reset(None, self.optimizer)
        self._reset_counts(slot)

    def load_adapter(
        self, directory: str | Path, *, slot: int = 0, optimizer_state: bool = False
    ) -> None:
        """Load a snapshot into one index. AdamW state starts fresh unless restored."""
        self._restore_adapter(directory, slot, optimizer_state=optimizer_state)

    def restore_adapter(self, snapshot: LoRASnapshot, *, slot: int = 0) -> None:
        """Replace a slot and restore any included Adam state, otherwise start fresh.

        Every rank supplies the same complete CPU snapshot. All ranks validate
        before any rank replaces the slot or clears pending gradients.
        """
        self._restore_adapter(snapshot, slot)

    def _restore_adapter(
        self,
        source: str | Path | LoRASnapshot,
        slot: int,
        *,
        optimizer_state: bool = False,
    ) -> None:
        from .adapters import agree_on_adapter
        from .checkpoint import LoRASnapshot, _stage_adapter

        if self._writer is not None:
            self._writer.flush()
        request = None
        try:
            if isinstance(source, LoRASnapshot):
                optimizer_state = source.optimizer_state is not None
            commit = _stage_adapter(
                self.model,
                source,
                adapter_slot=slot,
                optimizer=self.optimizer,
                optimizer_state=optimizer_state,
            )
            if self._group is not None:
                identity = (
                    source._identity()
                    if isinstance(source, LoRASnapshot)
                    else str(source)
                )
                request = (slot, optimizer_state, identity)
        finally:
            # A local read error must leave every rank's live state intact.
            if self._group is not None:
                agree_on_adapter(self._counts.device, request, "load")
        commit()
        self._reset_counts(slot)

    def capture_adapter(
        self, *, slot: int = 0, optimizer_state: bool = False
    ) -> LoRASnapshot | None:
        """Collect one slot on rank zero without file I/O or pending gradients.

        Call on all ranks in the same order. Other ranks return None.
        """
        from .checkpoint import _capture_adapter

        if not self._active:
            raise RuntimeError("Enter the Trainer context before capturing")
        if self._writer is not None:
            self._writer.flush()
        return _capture_adapter(
            self.model,
            slot,
            self.optimizer if optimizer_state else None,
            collective=dist.is_initialized(),
        )

    def save_adapter_async(
        self, directory: str | Path, *, slot: int = 0, optimizer_state: bool = False
    ) -> AdapterSave:
        """Snapshot one adapter while training continues. All ranks call in order.

        Call wait() on every rank before consuming the files. A subsequent save,
        load or normal context exit also waits and surfaces any writer error.
        As with save_adapter(), pending gradients are excluded.
        """
        from .async_checkpoint import AdapterWriter

        if not self._active:
            raise RuntimeError("Enter the Trainer context before saving")
        if self._writer is None:
            self._writer = AdapterWriter(self.model)
        return self._writer.save(
            directory, slot=slot, optimizer=self.optimizer if optimizer_state else None
        )

    def save_adapter(
        self, directory: str | Path, *, slot: int = 0, optimizer_state: bool = False
    ) -> None:
        """Export one adapter on rank zero. All training ranks call together.

        With optimizer_state, the snapshot also holds the adapter's AdamW
        moments and step counts. Pending gradients are not saved.
        """
        from .checkpoint import _finish_snapshot, _stage_snapshot

        if not self._active:
            raise RuntimeError("Enter the Trainer context before saving")
        if self._writer is not None:
            self._writer.flush()
        write = _stage_snapshot(
            self.model,
            directory,
            slot,
            self.optimizer if optimizer_state else None,
            collective=dist.is_initialized(),
        )
        _finish_snapshot(self._counts.device, write)


def _reserve_peer_workspace(
    model: nn.Module, count: int, cp: dist.ProcessGroup | None
) -> None:
    ep = getattr(model, "expert_parallel", None)
    reserve = getattr(model, "reserve_peer_workspace", None)
    if ep is None or reserve is None:
        return
    # CP peers have the same padded count. Only groups spanning data ranks
    # need to agree on a maximum before growing the shared workspace.
    if cp is None or cp.size() % ep.group.size():
        bound = next(model.parameters()).new_tensor(count, dtype=torch.int64)
        dist.all_reduce(bound, op=dist.ReduceOp.MAX, group=ep.group)
        count = int(bound.item())
    if count > getattr(model, "peer_tokens_per_rank", 0):
        reserve(1 << (count - 1).bit_length())


def _step_by_scale(
    optimizer: torch.optim.Optimizer, scaled: dict[Tensor, float]
) -> None:
    """Move each scaled B factor at alpha / rank times the learning rate."""
    groups = optimizer.param_groups
    grads = {p: p.grad for g in groups for p in g["params"] if p.grad is not None}
    base = [(g["lr"], g["weight_decay"]) for g in groups]
    try:
        for scale in sorted({scaled.get(p, 1.0) for p in grads}):
            for p, grad in grads.items():
                p.grad = grad if scaled.get(p, 1.0) == scale else None
            for group, (lr, decay) in zip(groups, base, strict=True):
                # The decoupled decay is lr * weight_decay, which stays as it was.
                group.update(lr=lr * scale, weight_decay=decay / scale)
            optimizer.step()
    finally:
        for p, grad in grads.items():
            p.grad = grad
        for group, (lr, decay) in zip(groups, base, strict=True):
            group.update(lr=lr, weight_decay=decay)


def _destroy_process_group() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def training_device() -> Generator[torch.device]:
    """Bind this worker to its device and initialize the torchrun process group.

    For expert parallelism, call `build_model` inside this context so each
    rank can load just its own shard.
    """
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    require_training_gpu(device)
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
    optimizer: AdamWConfig | MuonAdamWConfig = AdamWConfig(),
    offload_optimizer_state: float = 0.0,
) -> tuple[nn.Module, torch.optim.AdamW]:
    """Shard or register replicas and initialize the requested optimizer."""
    from .fsdp import local_parameters, shard_model
    from .optimizer.accumulation import (
        configure_gradient_accumulation,
        full_fine_tuning,
    )
    from .optimizer.sharding import optimizer_shards
    from .parameter_policy import compressed_gradients

    offload_optimizer_state = validate_offload_fraction(offload_optimizer_state)
    full = full_fine_tuning(model)
    if isinstance(optimizer, MuonAdamWConfig):
        if not full:
            raise ValueError("MuonAdamW requires full fine-tuning (lora_rank=0)")
        moment_dtype = DType.FP32
    elif isinstance(optimizer, AdamWConfig):
        moment_dtype = optimizer.moment_dtype
        if not full and moment_dtype != DType.FP32:
            raise ValueError(
                "BF16 optimizer moments require full fine-tuning (lora_rank=0)"
            )
    else:
        raise TypeError("optimizer must be AdamWConfig() or MuonAdamWConfig()")
    configured = getattr(model, "loom_parallelism", None)
    layout = (
        parallelism or configured or getattr(model, "_fsdp_wire_layout", Parallelism())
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
    cuda = device.type == "cuda"
    shards = None
    block_shapes = {}
    if full:
        if getattr(model, "mxfp8_training", False):
            from .block_scaled_tensor import MXFP8Parameter
            from .models.mxfp8 import training_weights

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
    if isinstance(optimizer, MuonAdamWConfig):
        from .optimizer.muon import muon_groups

        groups = muon_groups(model, groups)
    if (
        isinstance(optimizer, MuonAdamWConfig)
        or moment_dtype == DType.BF16
        or shards
        or (cuda and offload_optimizer_state)
        or any(p.dtype in (torch.float16, torch.bfloat16) for p in params)
    ):
        ep = getattr(model, "expert_parallel", None)
        offsets = None
        if ep is not None and moment_dtype == DType.BF16:
            offsets = {p: ep.group.rank() * p.numel() for p in owners}
        opt = AdamW(
            groups,
            moment_dtype=moment_dtype,
            expert_offsets=offsets,
            lr=lr,
            fused=cuda,
            foreach=False,
            offload_optimizer_state=offload_optimizer_state if cuda else 0.0,
            shards=shards,
        )
        if block_shapes:
            from .models.mxfp8 import pack_training_weights

            pack_training_weights(model, opt)
    else:
        opt = torch.optim.AdamW(groups, lr=lr, fused=cuda, foreach=False)
    return model, opt


def _register_replicas(model: nn.Module, broadcast_buffers: bool) -> None:
    """Start every replica from rank 0's weights and reduce over the world."""
    from torch.distributed.utils import (
        _sync_module_states,
        _verify_param_shape_across_processes,
    )

    from .block_scaled_tensor import broadcast_block_scaled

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


@contextmanager
def temporary_update(
    model: nn.Module, optimizer: torch.optim.AdamW
) -> Generator[torch.optim.AdamW]:
    """Run one warmup or trace step without changing weights, optimizer state or RNG."""
    params = [
        p.detach().to_local() if isinstance(p, DTensor) else p.detach()
        for group in optimizer.param_groups
        for p in group["params"]
    ]
    saved = [p.detach().clone() for p in params]
    # Keep warmup on the same optimizer path, including any FP32 masters.
    from .optimizer.adam import fresh_optimizer
    from .optimizer.sharding import refresh_weights

    scratch = fresh_optimizer(optimizer)
    if isinstance(scratch, AdamW):
        scratch.discard_after_step = True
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
                refresh_weights(params, saved)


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
    configs = getattr(model, "lora_adapters", ())
    invalid = _invalid_adapter_slots(batches, configs) if configs else False
    if rank % layout.cp == 0:
        # CP peers share documents. EP places their experts on the same mesh.
        alignment = 2 * layout.cp if layout.cp > 1 else 1
        for batch in batches:
            widths = batch.physical_lengths
            useful.extend(batch.packed.real_lengths if batch.packed else widths)
            widths = aligned_document_lengths(widths, alignment)
            physical.extend(widths)
            slots.extend(batch._slots or (0,) * len(widths))
        if not invalid:
            real_work = batch_flop_count(model, useful, adapter_slots=slots).total
            padded_work = batch_flop_count(model, physical, adapter_slots=slots).total
    # Coordinate invalid routes across ranks.
    work = [sum(useful), real_work, sum(physical), padded_work, 0]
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
    tokens, unpadded, padded_tokens, padded, _ = work
    capacity = (
        peak_tflops * elapsed_ms * 1e9 if peak_tflops and elapsed_ms > 0 else None
    )
    return {
        "total_ms": elapsed_ms,
        "peak_allocated_bytes": int(peak_bytes) if device.type == "cuda" else None,
        "physical_tokens": padded_tokens,
        "unpadded_tokens": tokens,
        "model_flops_unpadded": unpadded,
        "model_flops_padded": padded,
        "dense_bf16_peak_tflops": peak_tflops,
        "mfu_unpadded_percent": 100 * unpadded / capacity if capacity else None,
        "mfu_padded_percent": 100 * padded / capacity if capacity else None,
    }
