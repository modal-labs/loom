"""Packed microbatches, model execution and gradient reduction."""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from . import IGNORE_INDEX
from .kernels.attention.cp.layout import aligned_document_lengths, document_zigzag_spans
from .kernels.rounding import RoundingKey, bind_rounding_seed, validate_sr_seed
from .multimodal import ImageBatch, ImageFeatures
from .optimizer.adam import MasterAdamW
from .optimizer.sharding import OptimizerShard, reduce_scatter_gradients
from .parallelism import (
    ContextShard,
    ExpertParallel,
    expert_shards,
)

if TYPE_CHECKING:
    from .layers.adapter_routing import AdapterRouting
    from .layers.context import TokenLayout
    from .layers.head import _HeadLoss


def _training_group(model: nn.Module) -> dist.ProcessGroup | None:
    # training_optimizer marks a model whose ranks hold full replicas. The
    # world is None outside a process group, so the same model then trains alone.
    if (
        isinstance(model, FSDPModule)
        or getattr(model, "expert_parallel", None) is not None
        or getattr(model, "loom_replicas", False)
    ):
        return dist.group.WORLD
    return None


def _average_gradients(
    grads: list[Tensor], copies: dist.ProcessGroup | None, world_size: int
) -> None:
    if not grads:
        return
    if copies is None:
        # Routed backward already accumulated every source in this EP group.
        torch._foreach_div_(grads, world_size)
        return
    for bucket in torch._utils._take_tensors(grads, 25 * 1024 * 1024):
        flat = torch._utils._flatten_dense_tensors(bucket)
        dist.all_reduce(flat, group=copies)
        flat.div_(world_size)
        # A large gradient has its own bucket and is reduced in place.
        if len(bucket) > 1 or not bucket[0].is_contiguous():
            torch._foreach_copy_(
                bucket, torch._utils._unflatten_dense_tensors(flat, bucket)
            )
        # Free a packed copy before the next bucket allocates its own.
        del flat


def _synchronize_local_gradients(
    slots: list[list[nn.Parameter]],
    sharded: set[nn.Parameter],
    ep: ExpertParallel | None,
    group: dist.ProcessGroup,
    shards: dict[Tensor, OptimizerShard],
    rounding: RoundingKey | None,
) -> None:
    """Agree on all used leaves in one host round trip before reducing any gradients."""
    local = [p for params in slots for p in params]
    if not local:
        return
    world_size = group.size()
    flags: list[int] = [p.grad is not None for p in local]
    if rounding is not None:
        # MAX over negated ranks picks the lowest contributor. An idle
        # owner still rounds its share of the gradients from other ranks.
        idle = not any(flags)
        source = world_size if idle else group.rank()
        flags = [idle, -source, *flags]
    active = torch.tensor(flags, dtype=torch.int32, device=local[0].device)
    dist.all_reduce(active, op=dist.ReduceOp.MAX, group=group)
    used = iter(active.tolist())
    if rounding is not None:
        any_idle, source = next(used), -next(used)
        if any_idle and source < world_size:
            rounding.seed_idle_ranks(group, source, idle=idle)
    for params in slots:
        # Keep a slot's bucket boundaries independent of its neighbors.
        replicated_grads, shard_grads, partitioned = [], [], []
        for parameter in params:
            # AdamW skips globally inactive leaves. If any rank used this
            # parameter, an empty shard participates with a zero gradient.
            if not next(used):
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter, dtype=parameter.grad_dtype)
            if parameter in shards:
                partitioned.append(parameter)
                continue
            (shard_grads if parameter in sharded else replicated_grads).append(
                parameter.grad
            )
        reduce_scatter_gradients(partitioned, shards)
        _average_gradients(replicated_grads, group, world_size)
        _average_gradients(shard_grads, ep.replica_group if ep else None, world_size)


@dataclass
class StepMetrics:
    grad_norm: float
    extra_metrics: dict[str, float] = field(default_factory=dict)
    skipped_slots: tuple[int, ...] = ()
    updated_slots: tuple[int, ...] = ()

    @classmethod
    def from_slot_norms(cls, norms: dict[int, Tensor]) -> StepMetrics:
        """Read global norms once before Adam updates any state."""
        if not norms:
            return cls(0.0)
        per_slot = torch.stack(list(norms.values())).tolist()
        skipped = tuple(
            i for i, n in zip(norms, per_slot, strict=True) if not math.isfinite(n)
        )
        if len(skipped) == len(norms):
            raise FloatingPointError(f"Nonfinite gradients in slots {skipped}")
        return cls(
            math.hypot(*(n for n in per_slot if math.isfinite(n))),
            skipped_slots=skipped,
            updated_slots=tuple(
                i for i, n in zip(norms, per_slot, strict=True) if math.isfinite(n)
            ),
        )


# PyTorch installs these properties by changing its module class at import time.
_deterministic = cast(
    torch.utils.deterministic._Deterministic, torch.utils.deterministic
)


@contextmanager
def _invariant_matmul() -> Generator[None]:
    """Keep a single FP32 accumulation over K regardless of the BF16 row count."""
    if not torch.cuda.is_initialized():
        yield
        return
    cuda = torch.backends.cuda
    previous = cuda.preferred_blas_library()
    reduction = (
        cuda.matmul.allow_bf16_reduced_precision_reduction,
        cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        # Even deterministic cuBLAS can select split-K for shorter packs.
        cuda.preferred_blas_library("cublaslt")
        cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        yield
    finally:
        cuda.matmul.allow_bf16_reduced_precision_reduction = reduction
        cuda.preferred_blas_library(previous)


@contextmanager
def _deterministic_training() -> Generator[None]:
    """Require ordered reductions, including FA4 backward, within the runner."""
    previous = torch.get_deterministic_debug_mode()
    fill = _deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        # Kernels write their outputs before use. Avoid filling every empty buffer.
        _deterministic.fill_uninitialized_memory = False
        # Include full fine-tuning, custom forwards, replay and graph capture.
        with _invariant_matmul():
            yield
    finally:
        # A host application may use warn-only mode outside Loom.
        _deterministic.fill_uninitialized_memory = fill
        torch.set_deterministic_debug_mode(previous)


def _gradient_norm(grads: list[Tensor], device: torch.device) -> Tensor:
    """Batch the many small FP32 adapter norms, keeping FP32 accumulation for BF16."""
    if all(
        g.dtype == torch.float32 and not g.is_sparse and g.device == device
        for g in grads
    ):
        return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))

    norms = []
    for grad in grads:
        if grad.is_sparse:
            grad = grad.coalesce().values()
        dtype = torch.promote_types(grad.dtype, torch.float32)
        norms.append(torch.linalg.vector_norm(grad, dtype=dtype).to(device))
    return torch.linalg.vector_norm(torch.stack(norms))


def _reduce_and_clip(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    slots: list[list[nn.Parameter]],
    scales: dict[int, float],
    *,
    max_grad_norm: float = 0.0,
) -> dict[int, Tensor]:
    """Synchronize selected slots together, then normalize and clip each independently."""
    ep = getattr(model, "expert_parallel", None)
    fsdp = isinstance(model, FSDPModule)
    sharded = expert_shards(model) if ep else set()
    replicas = _training_group(model)
    full = (
        optimizer
        if isinstance(optimizer, MasterAdamW) and optimizer.shards is not None
        else None
    )
    shards = (full.shards if full is not None else None) or {}
    if replicas is not None:
        # A preconfigured 2D FSDP mesh already synchronized its replicas in
        # backward. A 1D submesh leaves that reduction to the optimizer step.
        local = [
            [
                p
                for p in slots[i]
                if not isinstance(p, DTensor)
                or (p in shards and p.device_mesh.ndim == 1)
            ]
            for i in scales
        ]
        rounding = None
        if not fsdp and ep is None:
            # All ZeRO-1 rounding sites on this rank share one seed.
            rounding = next(
                (s.rounding for s in shards.values() if s.rounding is not None), None
            )
        _synchronize_local_gradients(local, sharded, ep, replicas, shards, rounding)

    # Count one copy of every shard. EP groups and FSDP groups may
    # intersect, so use a world reduction when both are present.
    group = dist.group.WORLD if fsdp or shards else ep.group if ep else None
    rank = dist.get_rank(group) if group is not None else 0
    ep_size = ep.group.size() if ep else 1
    norms: dict[int, Tensor] = {}
    to_clip: dict[int, list[Tensor]] = {}
    for i, scale in scales.items():
        grads, owned = [], []
        for p in slots[i]:
            grad = p.grad
            if grad is None:
                continue
            if p in shards:
                grad = shards[p].view(grad)
                count = True
            elif isinstance(grad, DTensor):
                mesh = grad.device_mesh
                count = mesh.ndim != 2 or mesh.get_local_rank(0) == 0
                grad = grad.to_local()
            else:
                count = rank < (ep_size if p in sharded else 1)
            grads.append(grad)
            if count:
                owned.append(grad)
        if full is not None:
            # Full fine-tuning has one slot. Apply normalization and clipping
            # to the FP32 gradient as Adam stages each bucket, so we avoid
            # rounding twice more or allocating another model-sized buffer.
            full.gradient_multiplier = scale if scale != 1.0 else None
        elif grads and scale != 1.0:
            torch._foreach_mul_(grads, scale)
        if owned:
            norms[i] = _gradient_norm(owned, slots[i][0].device)
            if full is not None and scale != 1.0:
                norms[i].mul_(scale)
        elif group is not None and slots[i]:
            norms[i] = torch.zeros((), device=slots[i][0].device)
        if max_grad_norm > 0 and grads:
            to_clip[i] = grads

    if group is not None and norms:
        squares = torch.stack(list(norms.values())).double().square_()
        dist.all_reduce(squares, group=group)
        norms = dict(zip(norms, squares.sqrt_().unbind(), strict=True))
    for i, grads in to_clip.items():
        factor = (max_grad_norm / (norms[i] + 1e-6)).clamp(max=1.0)
        if full is not None:
            full.gradient_multiplier = factor * scales[i]
        else:
            torch._foreach_mul_(grads, factor)
    return norms


@dataclass(frozen=True)
class PackedDocuments:
    """Offsets include right padding within each independent document."""

    physical_lengths: tuple[int, ...]
    position_ids: Tensor
    cu_seqlens: Tensor = field(init=False)
    real_lengths: tuple[int, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        lengths = self.physical_lengths
        if not lengths or min(lengths) < 1 or sum(lengths) >= 2**31:
            raise ValueError("Packed document lengths must fit positive int32 offsets")
        if self.position_ids.shape != (1, sum(lengths)):
            raise ValueError("Packed positions must span the physical document lengths")
        if not self.real_lengths:
            object.__setattr__(self, "real_lengths", self.physical_lengths)
        if len(self.real_lengths) != len(self.physical_lengths) or any(
            not 0 <= n <= width
            for n, width in zip(self.real_lengths, self.physical_lengths)
        ):
            raise ValueError(
                "each packed document needs a real length within its physical width"
            )
        # One set of document lengths defines attention boundaries, scoring,
        # adapter routing and CP, regardless of custom position IDs.
        offsets = torch.tensor(
            list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cpu"
        )
        object.__setattr__(
            self, "cu_seqlens", offsets.to(self.position_ids.device, non_blocking=True)
        )

    def target_mask(self, *, shifted: bool = True) -> Tensor:
        """Shifted labels also require a predecessor in the same document."""
        if self.real_lengths == self.physical_lengths:
            mask = torch.ones_like(self.position_ids, dtype=torch.bool)
            if shifted:
                mask.scatter_(1, self.cu_seqlens[None, :-1], False)
            return mask
        # RoPE positions may be clipped in padding, so use physical offsets.
        mask = torch.zeros(
            (1, sum(self.physical_lengths)), dtype=torch.bool, device="cpu"
        )
        start = 0
        for width, real in zip(self.physical_lengths, self.real_lengths, strict=True):
            mask[:, start + int(shifted) : start + real] = True
            start += width
        return mask.to(self.position_ids.device)

    @classmethod
    def from_rows(cls, x: Tensor) -> PackedDocuments:
        count, width = x.shape[:2]
        positions = (
            torch.arange(width, device=x.device).expand(count, -1).reshape(1, -1)
        )
        return cls((width,) * count, positions)

    @classmethod
    def single(
        cls, width: int, device: torch.device | str, *, real_length: int | None = None
    ) -> PackedDocuments:
        """Represent a plain row, repeating its last position in CP padding."""
        positions = torch.arange(width, device=device)
        if real_length is None:
            real_length = width
        elif real_length < width:
            positions.clamp_max_(real_length - 1)
        return cls((width,), positions[None], real_lengths=(real_length,))

    @classmethod
    def from_lengths(
        cls,
        lengths: Sequence[int],
        device: torch.device | str,
        *,
        real_lengths: Sequence[int] | None = None,
    ) -> PackedDocuments:
        lengths = tuple(lengths)
        if not lengths or min(lengths) < 1 or sum(lengths) >= 2**31:
            raise ValueError(
                "packed documents require positive int32 lengths and offsets"
            )
        positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths])
        return cls(
            lengths,
            positions.unsqueeze(0).to(device),
            real_lengths=tuple(real_lengths) if real_lengths is not None else lengths,
        )


@dataclass(frozen=True)
class Microbatch:
    """Independent rows or one packed row, with optional per-document adapters and images.

    By default, each token predicts its successor in the same document.
    Pass int64 `target_ids` of shape [B, S] or [B, S, K] to specify one or
    K targets for every input position, including the last. Cross entropy
    counts each valid target once, including duplicates.

    Use `loom.IGNORE_INDEX` for a missing label. Its score is zero.
    To keep the score but exclude it from the loss, set the corresponding
    boolean `loss_mask` entry to False. The mask can match the inputs
    (all candidates at a position) or the targets.
    For next-token prediction, the mask applies to the token being predicted.

    Image offsets refer to real tokens within a document. Include a None entry
    for every text-only document in a mixed batch.

    Set sr_seed to replay backward stochastic rounding for LoRA or full
    fine-tuning. Omit it to use a fresh random seed on each backward.
    """

    input_ids: Tensor
    loss_mask: Tensor | None = None
    packed: PackedDocuments | None = None
    adapter_slots: Tensor | None = None
    images: tuple[ImageFeatures | None, ...] | None = None
    target_ids: Tensor | None = field(default=None, kw_only=True)
    sr_seed: int | None = field(default=None, kw_only=True)
    _images: ImageBatch | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _score_mask: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _slots: tuple[int, ...] = field(default=(), init=False, repr=False, compare=False)
    _token_slots: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        ids = self.input_ids
        targets = self.target_ids
        minimum = 2 if targets is None else 1
        if (
            ids.ndim != 2
            or ids.size(0) == 0
            or ids.size(1) < minimum
            or ids.dtype != torch.long
        ):
            raise ValueError(
                f"input_ids must be int64 [batch, sequence] with B >= 1 and S >= {minimum}"
            )
        if targets is not None and (
            targets.ndim not in (2, 3)
            or targets.shape[:2] != ids.shape
            or targets.size(-1) == 0
            or targets.device != ids.device
            or targets.dtype != torch.long
        ):
            raise ValueError(
                "target_ids must be int64 [B,S] or [B,S,K] on the input device"
            )
        mask = self.loss_mask
        if mask is not None and (
            (
                mask.shape != ids.shape
                and (targets is None or mask.shape != targets.shape)
            )
            or mask.device != ids.device
            or mask.dtype != torch.bool
        ):
            raise ValueError(
                "loss_mask must be boolean and match input_ids or target_ids shape and device"
            )
        valid = None
        if self.packed is not None:
            positions = self.packed.position_ids
            if (
                ids.size(0) != 1
                or positions.shape != ids.shape
                or positions.device != ids.device
            ):
                raise ValueError("packed positions must match the single input row")
            valid = self.packed.target_mask(shifted=targets is None)
        widths = self.packed.physical_lengths if self.packed else None
        count = len(widths or ids)
        validate_sr_seed(self.sr_seed)
        if self.images is not None:
            if len(self.images) != count:
                raise ValueError("Expected one image entry per document")
            if any(doc is not None for doc in self.images):
                images = ImageBatch.pack(self.images, ids, self.packed)
                object.__setattr__(self, "_images", images)
                if targets is None:
                    if valid is None:
                        valid = torch.ones_like(ids, dtype=torch.bool)
                    valid.view(-1).index_fill_(0, images.indices, False)
        if targets is not None:
            if targets.ndim == 3:
                if valid is not None:
                    valid = valid.unsqueeze(-1)
                if mask is not None and mask.ndim == 2:
                    mask = mask.unsqueeze(-1)
            labels = targets != IGNORE_INDEX
            valid = labels if valid is None else labels & valid
        if valid is not None:
            # Keep scores for prompts excluded only from the training loss.
            object.__setattr__(self, "_score_mask", valid)
            object.__setattr__(
                self, "loss_mask", valid if mask is None else valid & mask
            )
        slots = self.adapter_slots
        if slots is not None:
            if slots.dtype not in (torch.int32, torch.int64) or (
                slots.device.type != "cpu" and slots.device != ids.device
            ):
                raise ValueError(
                    "adapter_slots must contain integer IDs on CPU or the token device"
                )
            if slots.ndim != 1 or slots.numel() != count:
                raise ValueError("expected one adapter slot per document")
            values = tuple(slots.tolist())
            if any(slot < 0 for slot in values):
                raise ValueError("adapter slots must be nonnegative")
            object.__setattr__(self, "_slots", values)
            slots = slots.to(ids.device, non_blocking=True)
            # Kernels route each token. Documents share a row when packed.
            if widths is None:
                # Keep the validated routing independent of caller-owned storage.
                slots = slots.clone()[:, None].expand_as(ids)
            else:
                slots = slots.repeat_interleave(
                    slots.new_tensor(widths, dtype=torch.long), output_size=ids.numel()
                ).view_as(ids)
            object.__setattr__(self, "_token_slots", slots)

    def as_packed(self) -> Microbatch:
        """Flatten equal-width documents without losing labels, slots or image offsets."""
        if self.packed is not None:
            return self
        ids = self.input_ids

        def flatten(x: Tensor | None) -> Tensor | None:
            return None if x is None else x.flatten(0, 1)[None]

        return Microbatch(
            ids.reshape(1, -1),
            flatten(self.loss_mask),
            PackedDocuments.from_rows(ids),
            torch.tensor(self._slots, device="cpu") if self._slots else None,
            images=self.images,
            target_ids=flatten(self.target_ids),
            sr_seed=self.sr_seed,
        )


def _input_rows(batch: Microbatch, order: tuple[int, ...] | None) -> Tensor | None:
    """Map the grouped inputs to flat source positions. None means identity."""
    ids, packed = batch.input_ids, batch.packed
    if order is None:
        if packed is None or packed.real_lengths == packed.physical_lengths:
            return None
        rows = torch.arange(ids.numel(), device=ids.device)
    else:
        # Recover each document's original span from the actual packing order.
        widths = packed.physical_lengths if packed else (ids.size(1),) * ids.size(0)
        original = [0] * len(order)
        for index, width in zip(order, widths, strict=True):
            original[index] = width
        offsets = list(accumulate(original, initial=0))
        spans = tuple((offsets[i], offsets[i + 1]) for i in order)
        rows = _span_columns(spans, ids.device)
    rows = rows.view_as(ids)
    if packed is not None and packed.real_lengths != packed.physical_lengths:
        rows.masked_fill_(~packed.target_mask(shifted=False), -1)
    return rows


def _align_packed_batch(
    batch: Microbatch, alignment: int, pad_token_id: int, rows: Tensor | None = None
) -> tuple[Microbatch, Tensor | None]:
    """Align each document and mark newly inserted padding with source index -1."""
    packed = batch.packed
    assert packed is not None and batch.loss_mask is not None
    lengths = packed.physical_lengths
    aligned = aligned_document_lengths(lengths, alignment)
    if aligned == lengths:
        return batch, rows
    if sum(aligned) >= 2**31:
        raise ValueError("aligned packed documents require int32 attention offsets")
    device = batch.input_ids.device
    sizes = torch.tensor(aligned, device=device)
    source_sizes = sizes.new_tensor(lengths)
    # Map every padded column to a source token. A new pad keeps a valid
    # (possibly already clipped) position.
    per_column = torch.repeat_interleave(
        torch.arange(len(lengths), device=device), sizes, output_size=sum(aligned)
    )
    offsets = sizes.cumsum(0) - sizes
    source_offsets = source_sizes.cumsum(0) - source_sizes
    positions = torch.arange(sum(aligned), device=device) - offsets[per_column]
    last = source_sizes[per_column] - 1
    columns = source_offsets[per_column] + torch.minimum(positions, last)
    pad = positions > last
    batch = Microbatch(
        batch.input_ids.index_select(1, columns).masked_fill_(pad, pad_token_id),
        batch.loss_mask.index_select(1, columns),
        PackedDocuments(
            aligned,
            packed.position_ids.index_select(1, columns),
            real_lengths=packed.real_lengths,
        ),
        torch.tensor(batch._slots, device="cpu") if batch._slots else None,
        images=batch.images,
        target_ids=batch.target_ids.index_select(1, columns)
        if batch.target_ids is not None
        else None,
        sr_seed=batch.sr_seed,
    )
    rows = columns[None] if rows is None else rows.index_select(1, columns)
    return batch, rows.masked_fill_(pad, -1)


def _span_columns(spans: tuple[tuple[int, int], ...], device: torch.device) -> Tensor:
    if len(spans) <= 2:
        return torch.cat([torch.arange(lo, hi, device=device) for lo, hi in spans])
    # A packed rank can own hundreds of spans. Construct its index vector
    # with a bounded number of CUDA launches instead of launching once per span.
    sizes = tuple(hi - lo for lo, hi in spans)
    local_starts = accumulate(sizes, initial=0)
    shifts = tuple(lo - start for (lo, _), start in zip(spans, local_starts))
    return torch.arange(sum(sizes), device=device) + torch.repeat_interleave(
        torch.tensor(shifts, device=device),
        torch.tensor(sizes, device=device),
        output_size=sum(sizes),
    )


def prepare_microbatch(
    batch: Microbatch,
    context_group: dist.ProcessGroup | None,
    *,
    pad_token_id: int = 0,
    order: tuple[int, ...] | None = None,
    model: nn.Module | None = None,
) -> dict[str, Any]:
    """Align labels globally, then slice the columns owned by this rank.

    For a grouped batch, `order` gives each document's original index.
    `row_indices` follows the input positions, before any next-token shift.
    """
    from .layers.context import TokenLayout
    from .models.base import Model

    cp = dist.get_world_size(context_group) if context_group is not None else 1
    source = batch
    original_rows = batch.input_ids.size(0)
    external = (
        model is not None and not isinstance(model, Model) and batch.packed is None
    )
    # External torch modules can require [B, S] and have no packed attention API.
    if not external or cp > 1:
        batch = batch.as_packed()
    rows = _input_rows(batch, order)
    if rows is None and batch.packed is not None and original_rows > 1 and cp == 1:
        rows = torch.arange(batch.input_ids.numel(), device=batch.input_ids.device)[
            None
        ]
    shift = int(batch.target_ids is None)
    if cp == 1:
        return {
            "input_ids": batch.input_ids,
            "row_indices": rows,
            "target_ids": batch.input_ids[:, 1:]
            if batch.target_ids is None
            else batch.target_ids,
            "score_mask": batch._score_mask[:, shift:]
            if batch._score_mask is not None
            else None,
            "target_mask": batch.loss_mask[:, shift:]
            if batch.loss_mask is not None
            else None,
            "layout": TokenLayout(batch.packed) if batch.packed is not None else None,
            "adapter_slots": batch._token_slots,
            "images": batch._images,
        }
    assert context_group is not None
    batch, rows = _align_packed_batch(batch, 2 * cp, pad_token_id, rows)
    ids, packed = batch.input_ids, batch.packed
    assert (
        packed is not None
        and batch.loss_mask is not None
        and batch._score_mask is not None
    )
    rank = dist.get_rank(context_group)
    spans = document_zigzag_spans(packed.physical_lengths, cp, rank)
    columns = _span_columns(spans, ids.device)
    total = ids.size(1)
    targets = batch.target_ids if batch.target_ids is not None else ids
    target_columns = (columns + 1).clamp_max(total - 1) if shift else columns
    score_mask = batch._score_mask.index_select(1, target_columns)
    if shift:
        score_mask &= columns + 1 < total
    valid = (
        score_mask
        if batch.loss_mask is batch._score_mask
        else (score_mask & batch.loss_mask.index_select(1, target_columns))
    )
    if external and shift:
        # Custom heads see masked labels too. Clamp within each unpadded row.
        next_columns = (columns[: total // cp // original_rows] + 1).clamp_max(
            source.input_ids.size(1) - 1
        )
        local_targets = source.input_ids.index_select(1, next_columns)
    else:
        local_targets = targets.index_select(1, target_columns)
        if not shift:
            local_targets.masked_fill_(~score_mask, IGNORE_INDEX)
    positions = packed.position_ids.index_select(1, columns)
    local_ids = ids.index_select(1, columns)
    rows = columns[None] if rows is None else rows.index_select(1, columns)
    images = batch._images
    local = {
        "input_ids": local_ids,
        "row_indices": rows,
        "target_ids": local_targets,
        "score_mask": score_mask,
        "target_mask": valid,
        "adapter_slots": batch._token_slots.index_select(1, columns)
        if batch._token_slots is not None
        else None,
    }
    if external:
        # A custom module can rely on the batch dimension to isolate rows.
        total //= original_rows
        positions = positions.view(original_rows, -1)
        images, columns = source._images, columns[: total // cp]
        local = {
            k: v.view(original_rows, -1, *v.shape[2:]) if v is not None else None
            for k, v in local.items()
        }
    shard = ContextShard(
        context_group, positions, spans[0][0], total, (total // cp,) * cp
    )
    # Single-document LoRA factories use the real length to exclude CP padding.
    use_layout = not external or (
        original_rows == 1 and bool(getattr(model, "lora_adapters", ()))
    )
    return {
        **local,
        "images": images.shard(rank, columns) if images else None,
        "layout": TokenLayout(packed, shard) if use_layout else None,
        "factory_shard": None if use_layout else shard,
    }


def context_token_counts(
    batch: Microbatch,
    lengths: Sequence[int],
    cp: int,
    cp_rank: int,
) -> tuple[int, int, int]:
    """Count physical tokens, real tokens and document starts in this CP shard."""
    rows, length = batch.input_ids.shape
    widths = batch.packed.physical_lengths if batch.packed else (length,) * rows
    if cp == 1:
        return rows * length, sum(lengths), sum(n > 0 for n in lengths)
    physical = aligned_document_lengths(widths, 2 * cp)
    spans = iter(document_zigzag_spans(physical, cp, cp_rank))
    real = docs = 0
    for start, n in zip(accumulate(physical[:-1], initial=0), lengths, strict=True):
        for lo, hi in (next(spans), next(spans)):
            real += max(0, min(hi, start + n) - lo)
            docs += int(n > 0 and lo == start)
    return sum(physical) // cp, real, docs


def _order_step_documents(
    model: nn.Module,
    microbatches: Sequence[Microbatch],
    context_group: dist.ProcessGroup | None,
) -> tuple[Sequence[Microbatch], list[tuple[int, ...]] | None]:
    group = _training_group(model)
    adapter_count = getattr(model, "num_adapters", None)
    # Replicas of a multi-adapter model may see only the implicit default
    # slot on one rank. All such replicas must agree on the backward count.
    if (adapter_count is not None and adapter_count > 1) or (
        adapter_count is None
        and (
            group is not None or any(b.adapter_slots is not None for b in microbatches)
        )
    ):
        from .batch_order import order_adapter_microbatches

        cp = dist.get_world_size(context_group) if context_group is not None else 1
        alignment = 2 * cp if cp > 1 else 1
        return order_adapter_microbatches(
            microbatches,
            group=group,
            cp_alignment=alignment,
        )
    return microbatches, None


def _invalid_adapter_slots(
    batches: Sequence[Microbatch], adapters: Sequence[object]
) -> bool:
    """Whether a document names a missing or unloaded adapter."""
    return any(
        slot >= len(adapters) or adapters[slot] is None
        for batch in batches
        for slot in batch._slots or (0,)
    )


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
        if targets.ndim == 3:
            assert mask is not None
            mask = mask.sum(-1)
        valid = torch.ones_like(ids) if mask is None else mask.reshape(-1).long()
        counts.scatter_add_(0, ids, valid)
    return counts


def _validate_inputs(
    model: nn.Module,
    batches: Sequence[Microbatch],
    group: dist.ProcessGroup | None,
    *,
    prepared: Sequence[dict] = (),
    length: int = 0,
    cap: int | None = None,
) -> list[int]:
    """Reject invalid inputs across the group before model collectives or GPU indexing."""
    adapters = getattr(model, "lora_adapters", ())
    invalid = (
        _invalid_adapter_slots(batches, adapters)
        if adapters
        else any(b.adapter_slots is not None for b in batches)
    )
    vocab = getattr(model, "vocab_size", None)
    # Piggyback on the standalone step's target-count reduction.
    slots = max(1, len(adapters)) if prepared else 0
    status = batches[0].input_ids.new_tensor(
        [invalid, cap is not None and length > cap, 0, 0, *([0] * slots)]
    )
    if not invalid:
        for local in prepared:
            status[4:].add_(_count_targets(local, slots))
    for batch in batches:
        ids = batch.input_ids
        if vocab is not None:
            status[2] += ((ids < 0) | (ids >= vocab)).any()
            if (targets := batch.target_ids) is not None:
                status[2] += (
                    (targets != IGNORE_INDEX) & ((targets < 0) | (targets >= vocab))
                ).any()
        if batch._images is not None:
            status[3] += batch._images.invalid_for(model, ids)
    if group is not None:
        dist.all_reduce(status, group=group)
    invalid, over, bad_ids, bad_images, *counts = status.tolist()
    if invalid:
        raise ValueError(
            "A microbatch references an invalid or unloaded LoRA adapter slot"
        )
    if over:
        raise ValueError(
            f"Microbatch exceeds microbatch_tokens={cap} per CP group after padding"
        )
    if bad_ids:
        raise ValueError("Token ID outside model vocabulary")
    if bad_images:
        raise ValueError("Image features do not match model or image placeholders")
    return counts


def _document_routing(
    module: nn.Module,
    batch: Microbatch,
    prepared: dict,
    context_group: dist.ProcessGroup | None,
) -> AdapterRouting | None:
    """Compute local adapter spans once from validated, sorted document lengths."""
    if not getattr(module, "lora_adapters", ()):
        return None
    from .layers.adapter_routing import AdapterRouting

    degree = context_group.size() if context_group is not None else 1
    ids = prepared["input_ids"]
    layout = prepared["layout"]
    if not ids.is_cuda:
        return None
    widths = (
        tuple(n // degree for n in layout.documents.physical_lengths)
        if layout is not None
        else (ids.size(1),) * ids.size(0)
    )
    slots = prepared["adapter_slots"]
    return AdapterRouting.from_documents(
        slots if slots is not None else torch.zeros_like(ids),
        widths,
        batch._slots or (0,) * len(widths),
    )


def _lora_batch(batch: dict, routing: AdapterRouting | None) -> dict:
    return batch if routing is None else dict(batch, adapter_slots=routing)


def _moe_replay(
    model: nn.Module, sr_seed: int | None = None
) -> AbstractContextManager[None]:
    """Scoring reuses captured forwards without changing the training seed."""
    graphs = getattr(model, "_moe_graphs", None)
    if torch.is_grad_enabled():
        bind_rounding_seed(model, sr_seed)
    elif graphs is None or graphs.active or not graphs.buckets:
        return nullcontext()
    return graphs.activate() if graphs is not None and model.training else nullcontext()


@dataclass(frozen=True)
class _FactoryShard(ContextShard):
    packed: PackedDocuments | None = None


def _forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    head_chunk_size: int,
    head_loss: _HeadLoss | None = None,
) -> Tensor:
    """Run a prepared model with raw logits, selected scores or a head objective."""
    from .models.base import Model

    kwargs = {
        k: batch[k] for k in ("adapter_slots", "images") if batch.get(k) is not None
    }
    layout: TokenLayout | None = batch["layout"]
    if isinstance(model, Model):
        assert layout is not None
        kwargs["layout"] = layout
    elif layout is None:
        if shard := batch.get("factory_shard"):
            kwargs["context_parallel"] = _FactoryShard(**vars(shard))
    elif layout.cp is not None:
        # Preserve the context-shard contract of external module factories.
        kwargs["context_parallel"] = _FactoryShard(
            **vars(layout.cp), packed=layout.documents
        )
    else:
        kwargs["packed"] = layout.documents
    if head_chunk_size:
        kwargs["head_chunk_size"] = head_chunk_size
        if head_loss is not None:
            kwargs["head_loss"] = head_loss
        if batch["target_ids"].size(1) == batch["input_ids"].size(1):
            kwargs["target_ids"] = batch["target_ids"]
    return model(batch["input_ids"], **kwargs)
