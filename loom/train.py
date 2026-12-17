"""Shared training setup, warmup and step metrics."""

from __future__ import annotations

import atexit
import math
import os
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Literal, Self, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from .engine import (
    Microbatch,
    PackedDocuments,
    StepMetrics,
    StepResult,
    _deterministic_training,
    _forward_batch,
    _invalid_adapter_slots,
    _invariant_matmul,
    _moe_replay,
    _order_step_documents,
    _reduce_and_clip,
    _sft_objective,
    _training_group,
    _validate_inputs,
    prepare_microbatch,
    train_step,
)
from .flops import FlopBatch, FlopCount, require_flop_count
from .hardware import require_training_gpu, training_gpu_family
from .kernels.attention.cp_layout import aligned_document_lengths
from .layers.adapter_routing import AdapterRouting, ExpertDocuments
from .layers.expert_gradients import ExpertGradients
from .layers.lora_config import LoRAConfig
from .numerics import DType, ParameterNumerics, UnrepresentedDType
from .parallelism import (
    ExpertParallel,
    Parallelism,
    SupportsContextParallel,
    expert_shards,
)

if TYPE_CHECKING:
    from .async_checkpoint import AdapterSave, AdapterWriter

DEFAULT_MICROBATCH_TOKENS = 1 << 16
DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS = 16_384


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
    """Execution settings shared by policy, reference and standalone training."""

    parallelism: Parallelism = Parallelism()
    microbatch_tokens: int | None = DEFAULT_MICROBATCH_TOKENS
    training_precision: DType = DType.BF16
    expert_compute: DType = DType.BF16
    expert_grad_rounding: str = "stochastic"
    moe_cuda_graph_max_tokens: int = DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS
    activation_checkpointing: ActivationCheckpointing | None = (
        ActivationCheckpointing.PREACT_MXFP8
    )
    offload_optimizer_state: bool = False
    head_chunk_size: int | None = None
    fsdp_all_gather: str = "native"
    fsdp_reduce_scatter: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "training_precision", DType(self.training_precision))
        if self.training_precision not in (DType.BF16, DType.MXFP8):
            raise ValueError("training_precision must be bf16 or mxfp8")
        if self.training_precision == DType.MXFP8 and (
            self.expert_compute != DType.BF16
            or self.expert_grad_rounding != "stochastic"
        ):
            raise ValueError(
                "MXFP8 training uses stochastic rounding and excludes LoRA expert overrides"
            )
        if self.microbatch_tokens is not None and self.microbatch_tokens < 1:
            raise ValueError("microbatch_tokens must be positive")
        if not isinstance(self.offload_optimizer_state, bool):
            raise TypeError("offload_optimizer_state must be a boolean")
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
    ) or config.expert_compute != DType.BF16:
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
    from .models.base import Model

    limit = config.moe_cuda_graph_max_tokens
    if (
        not limit
        or not isinstance(model, Model)
        or training_gpu_family(next(model.parameters()).device) is None
    ):
        return
    from .layers.moe_graphs import MoEGraphs

    # A host runtime like Miles can supply its workspace lazily.
    if config.microbatch_tokens is not None:
        cp = config.parallelism.cp
        limit = min(limit, (config.microbatch_tokens + cp - 1) // cp)
    if limit:
        policy = config.activation_checkpointing
        model._moe_graphs = MoEGraphs(
            limit,
            variable=model.num_adapters > 1 or model.max_lora_rank is not None,
            recompute=bool(policy and policy.whole_layer),
            exact=config.parallelism.ep == 1 or not model.lora_adapters,
            sharded=config.parallelism.efsdp > 1
            and bool(getattr(model, "expert_banks", None)),
        )


class Trainer[Batch = dict]:
    """Execute one microbatch at a time and independently update LoRA adapters.

    By default, optim_step averages native losses over each slot's global
    valid targets. With a custom forward_fn it averages across ranks and
    leaves token normalization to loss_fn. Set loss_reduction="sum" to sum
    gradients across ranks before clipping in either case. In this mode a
    host can also call backward() directly and then optim_step().

    Without an existing process group, the context creates one for the rest of
    the process, so later contexts need the same num_gpus. Expert-parallel
    loaders read only the local shard when the group exists before
    build_model, as it does inside training_device().

    Without EP or FSDP, replicas start from rank 0's weights, and
    broadcast_buffers also copies rank 0's buffers, once, when the context
    starts. A model whose forward updates a buffer keeps it synchronized
    itself. EP and FSDP ranks keep the weights and buffers they were built with.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig = TrainingConfig(),
        *,
        lr: float = 1e-3,
        broadcast_buffers: bool = True,
        forward_fn: Callable[[nn.Module, Batch], Tensor] | None = None,
        loss_reduction: Literal["mean", "sum"] = "mean",
    ) -> None:
        if loss_reduction not in ("mean", "sum"):
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        self.loss_reduction = loss_reduction
        self.model = model
        self.config = config
        self.forward_fn = forward_fn
        self._lr = lr
        self._broadcast_buffers = broadcast_buffers
        self._active = False
        self._group: dist.ProcessGroup | None = None
        self._optimizer: torch.optim.AdamW | None = None
        self._writer: AdapterWriter | None = None
        self.context_group: dist.ProcessGroup | None = None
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
            try:
                self.policies = configure_fsdp_transport(
                    model,
                    layout,
                    all_gather=config.fsdp_all_gather,
                    reduce_scatter=config.fsdp_reduce_scatter,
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
                offload_optimizer_state=config.offload_optimizer_state,
            )
            self._bind(optimizer)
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

    @classmethod
    def _from_prepared(
        cls,
        model: nn.Module,
        optimizer: torch.optim.AdamW | None,
        *,
        forward_fn: Callable[[nn.Module, Batch], Tensor],
    ) -> Self:
        """Attach to a host runtime that already owns setup, scheduling and teardown."""
        trainer = cls(model, forward_fn=forward_fn)
        trainer._bind(optimizer)
        return trainer

    def _bind(self, optimizer: torch.optim.AdamW | None) -> None:
        from .adapters import parameters_by_slot

        self._group = _training_group(self.model)
        self._optimizer = optimizer
        self._params = (
            parameters_by_slot(self.model, optimizer) if optimizer is not None else []
        )
        self._document_params = self._params
        self._expert_gradients: ExpertGradients | None = None
        layout = self.config.parallelism
        if getattr(self.model, "document_lora", False) and layout.cp % layout.ep:
            from .layers.expert_lora import ExpertLoRA

            # EP spans independent data sources. Expert owners also see
            # documents from remote packs, unlike the dense projections.
            experts = {
                p
                for m in self.model.modules()
                if isinstance(m, ExpertLoRA)
                for p in m.parameters(recurse=False)
            }
            self._document_params = [
                [p for p in slot if p not in experts] for slot in self._params
            ]
            self._expert_gradients = ExpertGradients(
                [[p for p in slot if p in experts] for slot in self._params]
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
        if self.forward_fn is None and getattr(self.model, "document_lora", False):
            return 0
        graphs = getattr(self.model, "_moe_graphs", None)
        return graphs.max_tokens if graphs is not None else 0

    @property
    def head_chunk_size(self) -> int:
        if self.config.head_chunk_size is not None:
            return self.config.head_chunk_size
        return (
            getattr(self.model, "cp_head_chunk_size", 0)
            if self.context_group is not None
            else 0
        )

    def _prepare_batch(
        self, microbatch: object
    ) -> tuple[dict, tuple[int, ...] | None, AdapterRouting | None]:
        if not isinstance(microbatch, Microbatch):
            raise TypeError("Supply forward_fn for a custom batch type")
        (batch,), order = _order_step_documents(
            self.model, [microbatch], self.context_group
        )
        module = self.model
        prepared = prepare_microbatch(
            batch, self.context_group, pad_token_id=getattr(module, "pad_token_id", 0)
        )
        _validate_inputs(
            module,
            [batch],
            self._group,
            length=prepared["input_ids"].numel() * self.config.parallelism.cp,
            cap=self.config.microbatch_tokens,
        )
        routing = None
        if getattr(module, "document_lora", False):
            ids = prepared["input_ids"]
            cp = prepared["context_parallel"]
            packed = cp.packed if cp is not None else prepared["packed"]
            if cp is not None and packed is None and ids.size(0) == 1:
                # A plain CP row uses clipped positions on its right padding.
                # Recurrent stacks recover global positions from the pack.
                # Even masked rows can change expert routing and SR offsets.
                length = batch.input_ids.size(1)
                positions = torch.arange(cp.global_length, device=ids.device)
                packed = PackedDocuments(
                    (cp.global_length,),
                    positions.clamp_max_(length - 1)[None],
                    real_lengths=(length,),
                )
                prepared["context_parallel"] = replace(cp, packed=packed)
            widths = (
                tuple(n // self.config.parallelism.cp for n in packed.physical_lengths)
                if packed is not None
                else (ids.size(1),) * ids.size(0)
            )
            slots = prepared["adapter_slots"]
            routing = AdapterRouting.from_documents(
                slots if slots is not None else torch.zeros_like(ids),
                widths,
                batch._slots or (0,) * len(widths),
            )
            ep: ExpertParallel | None = getattr(module, "expert_parallel", None)
            rng = (
                getattr(module, "rounding_rng", None)
                if self.config.expert_grad_rounding == "stochastic"
                and torch.is_grad_enabled()
                else None
            )
            keys = None
            if rng is not None:
                keys = torch.tensor(
                    batch._document_keys, dtype=torch.int64, device="cpu"
                ).to(ids.device, non_blocking=True)
                # CP peers can construct their own batches with randomly assigned IDs.
                if self.context_group is not None:
                    dist.broadcast(keys, group=self.context_group, group_src=0)
            if ep is not None or hasattr(module, "expert_banks") or rng is not None:
                routing = replace(
                    routing,
                    experts=ExpertDocuments.prepare(
                        routing,
                        ep.group if ep is not None else None,
                        self.config.parallelism.cp,
                        rounding_rng=rng,
                        document_keys=keys,
                    ),
                )
        return (
            prepared,
            order[0] if order and batch is not microbatch else None,
            routing,
        )

    @torch.no_grad()
    @_deterministic_training()
    def forward(self, microbatch: Microbatch | Batch) -> Tensor:
        """Score one hardware microbatch without modifying accumulated gradients."""
        if not self._active:
            raise RuntimeError("Enter the Trainer context before scoring")
        if self.forward_fn is not None:
            return self.forward_fn(self.model, cast(Batch, microbatch))
        batch, order, routing = self._prepare_batch(microbatch)
        if routing is not None:
            batch["adapter_slots"] = routing
        with self._matmul_context(batch):
            output = _forward_batch(self.model, batch, self.head_chunk_size)
        if order is None:
            return output
        assert isinstance(microbatch, Microbatch)
        return _restore_scores(output, microbatch, order, self.config.parallelism.cp)

    def _matmul_context(self, batch: dict) -> AbstractContextManager[None]:
        if batch["input_ids"].is_cuda and getattr(self.model, "document_lora", False):
            return _invariant_matmul()
        return nullcontext()

    @contextmanager
    def _document_batch(
        self, batch: dict, routing: AdapterRouting | None
    ) -> Generator[dict]:
        if routing is None:
            yield batch
            return
        with routing.accumulate_documents(self._document_params) as route:
            if self._expert_gradients is None:
                yield dict(batch, adapter_slots=route)
                return
            schedule = route.experts
            assert schedule is not None
            sources = tuple(
                tuple(slot for slot, _ in docs) for docs in schedule.sources
            )
            with self._expert_gradients.accumulate(sources) as weights:
                route = replace(route, experts=replace(schedule, weights=weights))
                yield dict(batch, adapter_slots=route)

    @_deterministic_training()
    def forward_backward(
        self,
        microbatch: Microbatch | Batch,
        loss_fn: Callable[[Tensor, Batch], Tensor | tuple[Tensor, dict]] | None = None,
    ) -> dict:
        """Accumulate one backward pass and return local, detached loss metrics.

        The default objective is next-token cross entropy. A native loss_fn receives
        (output, local_batch) and returns a sum over the valid local targets.
        A custom forward_fn owns layout and scaling. Its loss_fn gets the original
        input. Either loss can return a log dictionary alongside its scalar.
        All ranks make the same sequence of calls between updates.
        """
        if not self._active or self._optimizer is None:
            raise RuntimeError("forward_backward requires an active optimizer")
        # Local gradients wait for their slot's update. FSDP reduces its
        # DTensor parameters in backward.
        if self.forward_fn is not None:
            if loss_fn is None:
                raise ValueError("Custom forward_fn requires loss_fn for training")
            inputs = cast(Batch, microbatch)
            with _moe_replay(self.model):
                return _backward(loss_fn(self.forward_fn(self.model, inputs), inputs))

        batch, _, routing = self._prepare_batch(microbatch)
        counts = _count_targets(batch, len(self._params))
        with (
            self._matmul_context(batch),
            _moe_replay(self.model) if routing is None else nullcontext(),
            self._document_batch(batch, routing) as model_batch,
        ):
            if loss_fn is None:
                loss, value = _sft_objective(
                    self.model, model_batch, self.head_chunk_size, 1.0
                )
                result = loss, {"loss_sum": value, "target_tokens": counts.sum()}
            else:
                output = _forward_batch(self.model, model_batch, self.head_chunk_size)
                result = loss_fn(output, cast(Batch, batch))
            log = _backward(result)
        self._counts.add_(counts)
        if self.loss_reduction == "sum":
            assert isinstance(microbatch, Microbatch)
            self._native_slots.update(microbatch._slots or (0,))
        return log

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
            if self._expert_gradients is not None:
                self._expert_gradients.clear()
            self._counts.zero_()
            self._native_slots.clear()
            return
        for i in self._select(slot):
            for p in self._params[i]:
                p.grad = None
            self._reset_counts(i)

    def _reset_counts(self, slot: int) -> None:
        if self._expert_gradients is not None:
            self._expert_gradients.clear(slot)
        self._counts[slot] = 0
        self._native_slots.discard(slot)

    def _step_scales(self, selected: tuple[int, ...]) -> dict[int, float]:
        """Agree on the slot set and visit it in the same order on every rank."""
        world = 1
        if self._group is not None or self.loss_reduction == "sum":
            # A fixed shape prevents a collective mismatch even when another
            # rank requested different slots or rejected its arguments.
            chosen = set(selected)
            slots = range(len(self._params))
            flags = [[i in chosen for i in slots]]
            if self.loss_reduction == "sum":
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
            if self.loss_reduction == "sum":
                # Undo world averaging before clipping. External backward
                # has no target counts, so use gradient presence instead.
                native, gradients = activity
                return {
                    i: float(world)
                    for i in sorted(selected)
                    if (targets[i] if native[i] else gradients[i])
                }
        elif self.forward_fn is None:
            targets = self._counts.tolist()
        if self.forward_fn is not None:
            return dict.fromkeys(sorted(selected), 1.0)
        return {i: world / targets[i] for i in sorted(selected) if targets[i]}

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

        Supplied AdamW settings apply to this update only. Omitting slot selects
        all adapters. The reported norm combines finite updates before clipping.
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
                self.model, self._params, active, max_grad_norm=max_grad_norm
            )
            metrics = StepMetrics.from_slot_norms(norms)
            for i in metrics.skipped_slots:
                del active[i]

            # AdamW skips leaves with grad=None, including weight decay and the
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
        from .adapters import agree_on_adapter
        from .checkpoint import _stage_adapter

        if self._writer is not None:
            self._writer.flush()
        request = None
        try:
            commit = _stage_adapter(
                self.model,
                directory,
                adapter_slot=slot,
                optimizer=self.optimizer,
                optimizer_state=optimizer_state,
            )
            request = (slot, optimizer_state, str(directory))
        finally:
            # A local read error must leave every rank's live state intact.
            if self._group is not None:
                agree_on_adapter(self._counts.device, request, "load")
        commit()
        self._reset_counts(slot)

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


def _backward(result: Tensor | tuple[Tensor, dict]) -> dict:
    loss, log = (
        result if isinstance(result, tuple) else (result, {"loss": result.detach()})
    )
    loss.backward()
    return log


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


def _restore_scores(
    output: Tensor, batch: Microbatch, order: tuple[int, ...], cp: int
) -> Tensor:
    """Undo adapter grouping, preserving the local zigzag slice of each document."""
    inverse = sorted(range(len(order)), key=order.__getitem__)
    if batch.packed is None:
        return output.index_select(0, batch.input_ids.new_tensor(inverse))
    lengths = aligned_document_lengths(
        batch.packed.physical_lengths, 2 * cp if cp > 1 else 1
    )
    widths = [lengths[i] // cp for i in order]
    # A single-rank chunked head omits the very last prediction. Complete
    # the final document with a masked value before permuting it back.
    size = output.size(1)
    if size < sum(widths):
        output = torch.nn.functional.pad(output, (0, 1))
    pieces = output.split(widths, 1)
    return torch.cat([pieces[i] for i in inverse], 1)[:, :size]


def _count_targets(batch: dict, slots: int) -> Tensor:
    """Attribute each valid label to the adapter that produced its prediction."""
    targets = batch["target_ids"]
    mask = batch["target_mask"]
    routes = batch["adapter_slots"]
    counts = targets.new_zeros(slots)
    if routes is None:
        counts[0] = targets.numel() if mask is None else mask.sum()
    else:
        ids = routes[:, : targets.size(1)].reshape(-1).long()
        valid = torch.ones_like(ids) if mask is None else mask.reshape(-1).long()
        counts.scatter_add_(0, ids, valid)
    return counts


def sft_step(trainer: Trainer, microbatches: Sequence[Microbatch]) -> StepResult:
    """Time a standalone optimizer step with a single global token mean."""
    _require_idle(trainer)
    adapters = getattr(trainer.model, "lora_adapters", ())
    if any(c is not None and c.scale != 1 for c in adapters):
        raise ValueError("Adapters with alpha != rank step through Trainer.optim_step")
    try:
        return train_step(
            trainer.model,
            trainer.optimizer,
            microbatches,
            head_chunk_size=trainer.head_chunk_size,
            context_group=trainer.context_group,
        )
    finally:
        # A failed step must not block the next one with its own gradients.
        trainer.zero_grad()


def warmup(trainer: Trainer, microbatches: Sequence[Microbatch]) -> None:
    """Compile a complete SFT step without changing weights, optimizer or RNG state."""
    _require_idle(trainer)
    with temporary_update(trainer.model, trainer.optimizer) as scratch:
        train_step(
            trainer.model,
            scratch,
            microbatches,
            head_chunk_size=trainer.head_chunk_size,
            context_group=trainer.context_group,
        )


def _require_idle(trainer: Trainer) -> None:
    if trainer._writer is not None:
        trainer._writer.fence(range(len(trainer._params)))
    pending = any(
        p.grad is not None
        for group in trainer.optimizer.param_groups
        for p in group["params"]
    )
    if trainer._group is not None:
        # An adapter may have gradients on one replica only. Agree before a
        # peer enters the step's collectives.
        status = trainer._counts.new_tensor(pending)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=trainer._group)
        pending = bool(status.item())
    if pending:
        raise RuntimeError(
            "Finish or discard accumulated gradients before a standalone step"
        )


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
    offload_optimizer_state: bool = False,
) -> tuple[nn.Module, torch.optim.AdamW]:
    """Shard or register replicas, keeping AdamW masters and moments in FP32."""
    from .fsdp import local_parameters
    from .optimizer.adam import MasterAdamW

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
        _register_replicas(model, broadcast_buffers)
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
    cuda = device.type == "cuda"
    if (cuda and offload_optimizer_state) or any(
        p.dtype in (torch.float16, torch.bfloat16) for p in params
    ):
        optimizer = MasterAdamW(
            groups,
            lr=lr,
            fused=cuda,
            foreach=False,
            offload_optimizer_state=cuda and offload_optimizer_state,
        )
    else:
        optimizer = torch.optim.AdamW(groups, lr=lr, fused=cuda, foreach=False)
    return model, optimizer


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
    """Isolate a warmup or trace replay from the adapter, AdamW and RNG state."""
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
    from .optimizer.adam import fresh_optimizer

    scratch = fresh_optimizer(optimizer)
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
    configs = getattr(model, "lora_adapters", ())
    invalid = _invalid_adapter_slots(batches, configs) if configs else False
    if rank % layout.cp == 0:
        # CP peers share documents. EP places their experts on the same mesh.
        alignment = 2 * layout.cp if layout.cp > 1 else 1
        for batch in batches:
            if batch.packed is None:
                rows, width = batch.input_ids.shape
                useful.extend([width] * rows)
                widths = (width,) * rows
            else:
                useful.extend(batch.packed.real_lengths)
                widths = batch.packed.physical_lengths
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
