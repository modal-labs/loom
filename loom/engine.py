"""Packed microbatches, gradient reduction and standalone SFT timing."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import accumulate, repeat
from time import perf_counter
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from .kernels.attention.cp_layout import aligned_document_lengths, document_zigzag_spans
from .multimodal import ImageBatch, ImageFeatures
from .parallelism import (
    ContextShard,
    ExpertParallel,
    expert_shards,
)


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
) -> None:
    """Agree on all used leaves in one host round trip before reducing any gradients."""
    local = [p for params in slots for p in params]
    if not local:
        return
    active = torch.tensor(
        [p.grad is not None for p in local], dtype=torch.int32, device=local[0].device
    )
    dist.all_reduce(active, op=dist.ReduceOp.MAX, group=group)
    used = iter(active.tolist())
    world_size = dist.get_world_size(group)
    for params in slots:
        # Keep a slot's bucket boundaries independent of its neighbors.
        replicated_grads, shard_grads = [], []
        for parameter in params:
            # AdamW skips globally inactive leaves. If any rank used this
            # parameter, an empty shard participates with a zero gradient.
            if not next(used):
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            (shard_grads if parameter in sharded else replicated_grads).append(
                parameter.grad
            )
        _average_gradients(replicated_grads, group, world_size)
        _average_gradients(shard_grads, ep.replica_group if ep else None, world_size)


@dataclass
class StepMetrics:
    grad_norm: float
    extra_metrics: dict[str, float] = field(default_factory=dict)
    skipped_slots: tuple[int, ...] = ()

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
        )


# PyTorch installs these properties by changing its module class at import time.
_deterministic = cast(
    torch.utils.deterministic._Deterministic, torch.utils.deterministic
)


@contextmanager
def _deterministic_training() -> Generator[None]:
    """Require ordered reductions, including FA4 backward, within the runner."""
    previous = torch.get_deterministic_debug_mode()
    fill = _deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        # Kernels write their outputs before use. Avoid filling every empty buffer.
        _deterministic.fill_uninitialized_memory = False
        yield
    finally:
        # A host application may use warn-only mode outside Loom.
        _deterministic.fill_uninitialized_memory = fill
        torch.set_deterministic_debug_mode(previous)


@contextmanager
def _accumulate_gradients(model: nn.Module) -> Generator[None]:
    """Accumulate LoRA locally in microbatch order before the final reduction."""
    if isinstance(model, FSDPModule) and getattr(model, "num_adapters", 0):
        # Deferred reduction keeps the unsharded gradients alive. For full
        # training, reduce-scatter every backward to bound that memory instead.
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        yield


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
    if replicas is not None:
        # FSDP has already reduced its DTensor gradients in backward.
        local = [[p for p in slots[i] if not isinstance(p, DTensor)] for i in scales]
        _synchronize_local_gradients(local, sharded, ep, replicas)

    # Count one copy of every shard. EP groups and FSDP groups may
    # intersect, so use a world reduction when both are present.
    group = dist.group.WORLD if fsdp else ep.group if ep else None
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
            if isinstance(grad, DTensor):
                mesh = grad.device_mesh
                count = mesh.ndim != 2 or mesh.get_local_rank(0) == 0
                grad = grad.to_local()
            else:
                count = rank < (ep_size if p in sharded else 1)
            grads.append(grad)
            if count:
                owned.append(grad)
        if grads and scale != 1.0:
            torch._foreach_mul_(grads, scale)
        if owned:
            norms[i] = _gradient_norm(owned, slots[i][0].device)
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
        """Exclude padding and, for next-token prediction, each document start."""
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
    def from_lengths(
        cls,
        lengths: Sequence[int],
        device: torch.device | str,
        *,
        real_lengths: Sequence[int] | None = None,
    ) -> PackedDocuments:
        lengths = tuple(lengths)
        if not lengths or min(lengths) < 1 or sum(lengths) >= 2**31:
            raise ValueError("Packed document lengths must fit positive int32 offsets")
        positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths])
        return cls(
            lengths,
            positions.unsqueeze(0).to(device),
            real_lengths=tuple(real_lengths) if real_lengths is not None else lengths,
        )


@dataclass(frozen=True)
class Microbatch:
    """Independent rows or one packed row, with optional per-document adapters and images.

    Explicit target_ids [B,S] or [B,S,K] score each input position directly.
    -100 ignores a candidate. loss_mask selects positions for the loss only.
    Auxiliary tensors [B,S,...] follow the targets through sorting and CP,
    including the one-token shift when target_ids is omitted.

    Image offsets refer to real tokens within a document. Include a None entry
    for every text-only document in a mixed batch.
    """

    input_ids: Tensor
    loss_mask: Tensor | None = None
    packed: PackedDocuments | None = None
    adapter_slots: Tensor | None = None
    images: tuple[ImageFeatures | None, ...] | None = None
    target_ids: Tensor | None = field(default=None, kw_only=True)
    aux: dict[str, Tensor] = field(default_factory=dict, kw_only=True)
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
        if (
            ids.ndim != 2
            or ids.size(0) == 0
            or ids.size(1) < (2 if targets is None else 1)
            or ids.dtype != torch.long
        ):
            raise ValueError(
                "input_ids must be int64 [batch, sequence] with B >= 1 and S >= 2 unless targets are explicit"
            )
        if targets is not None and (
            targets.dtype != torch.long
            or targets.device != ids.device
            or targets.ndim not in (2, 3)
            or targets.shape[:2] != ids.shape
            or targets.size(-1) == 0
        ):
            raise ValueError(
                "target_ids must be int64 [B,S] or [B,S,K] on the token device"
            )
        for name, value in self.aux.items():
            if value.shape[:2] != ids.shape or value.device != ids.device:
                raise ValueError(
                    f"aux[{name!r}] must match input_ids shape [B,S,...] and device"
                )
        mask = self.loss_mask
        if mask is not None and (
            mask.shape != ids.shape
            or mask.device != ids.device
            or mask.dtype != torch.bool
        ):
            raise ValueError(
                "loss_mask must be boolean and match input_ids shape and device"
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
        if self.images is not None:
            if len(self.images) != (
                len(self.packed.physical_lengths) if self.packed else len(ids)
            ):
                raise ValueError("Expected one image entry per document")
            if any(doc is not None for doc in self.images):
                images = ImageBatch.pack(self.images, ids, self.packed)
                object.__setattr__(self, "_images", images)
                # Explicit labels may predict text from the last image patch.
                # Only implicit labels inherit the input's placeholder offsets.
                if targets is None:
                    if valid is None:
                        valid = torch.ones_like(ids, dtype=torch.bool)
                    valid.view(-1).index_fill_(0, images.indices, False)
        if valid is not None:
            # Suppress boundaries, padding and image placeholders even for
            # callers scoring prompts excluded from the training loss.
            object.__setattr__(self, "_score_mask", valid)
            object.__setattr__(
                self, "loss_mask", valid if mask is None else valid & mask
            )
        slots = self.adapter_slots
        if slots is not None:
            if (
                slots.dtype not in (torch.int32, torch.int64)
                or slots.device != ids.device
            ):
                raise ValueError(
                    "adapter_slots must contain integer IDs on the token device"
                )
            widths = self.packed.physical_lengths if self.packed else None
            if slots.ndim != 1 or slots.numel() != len(widths or ids):
                raise ValueError("expected one adapter slot per document")
            values = tuple(slots.tolist())
            if any(slot < 0 for slot in values):
                raise ValueError("adapter slots must be nonnegative")
            object.__setattr__(self, "_slots", values)
            # Kernels route each token. Documents share a row when packed.
            if widths is None:
                # Keep the validated routing independent of caller-owned storage.
                slots = slots.clone()[:, None].expand_as(ids)
            else:
                slots = slots.repeat_interleave(
                    slots.new_tensor(widths, dtype=torch.long), output_size=ids.numel()
                ).view_as(ids)
            object.__setattr__(self, "_token_slots", slots)


def _select_columns(
    value: Tensor, columns: Tensor, pad: Tensor, fill: int = 0
) -> Tensor:
    """Apply a shared column map to labels or arbitrary per-position features."""
    selected = value.index_select(1, columns)
    return selected.masked_fill_(pad.view(1, -1, *([1] * (value.ndim - 2))), fill)


def _align_packed_batch(
    batch: Microbatch, alignment: int, pad_token_id: int
) -> Microbatch:
    """Insert masked right padding within unaligned documents supplied directly to the trainer."""
    packed = batch.packed
    assert packed is not None and batch.loss_mask is not None
    lengths = packed.physical_lengths
    aligned = aligned_document_lengths(lengths, alignment)
    if aligned == lengths:
        return batch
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
    return Microbatch(
        batch.input_ids.index_select(1, columns).masked_fill_(pad, pad_token_id),
        batch.loss_mask.index_select(1, columns).masked_fill_(pad, False),
        PackedDocuments(
            aligned,
            packed.position_ids.index_select(1, columns),
            real_lengths=packed.real_lengths,
        ),
        batch.input_ids.new_tensor(batch._slots) if batch._slots else None,
        images=batch.images,
        target_ids=_select_columns(batch.target_ids, columns, pad, -100)
        if batch.target_ids is not None
        else None,
        aux={k: _select_columns(v, columns, pad) for k, v in batch.aux.items()},
    )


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


def _labels(
    targets: Tensor, score: Tensor | None, valid: Tensor | None, *, explicit: bool
) -> dict[str, Tensor | None]:
    if explicit:
        if targets.ndim == 3:
            score = score.unsqueeze(-1) if score is not None else None
            valid = valid.unsqueeze(-1) if valid is not None else None
        present = targets != -100
        score = present if score is None else score & present
        valid = present if valid is None else valid & present
    return {"target_ids": targets, "score_mask": score, "target_mask": valid}


def prepare_microbatch(
    batch: Microbatch,
    context_group: dist.ProcessGroup | None,
    *,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Align labels globally, then slice the columns owned by this rank."""
    if context_group is None or dist.get_world_size(context_group) == 1:
        targets = batch.target_ids

        def align(value: Tensor) -> Tensor:
            return value if targets is not None else value[:, 1:]

        return {
            "input_ids": batch.input_ids,
            **_labels(
                targets if targets is not None else batch.input_ids[:, 1:],
                align(batch._score_mask) if batch._score_mask is not None else None,
                align(batch.loss_mask) if batch.loss_mask is not None else None,
                explicit=targets is not None,
            ),
            "aux": {k: align(v) for k, v in batch.aux.items()},
            "packed": batch.packed,
            "adapter_slots": batch._token_slots,
            "images": batch._images,
            "context_parallel": None,
        }
    cp = dist.get_world_size(context_group)
    if batch.packed is not None:
        batch = _align_packed_batch(batch, 2 * cp, pad_token_id)
    ids = batch.input_ids
    length = ids.size(1)
    rank = dist.get_rank(context_group)
    docs = (
        batch.packed.physical_lengths
        if batch.packed
        else aligned_document_lengths((length,), 2 * cp)
    )
    spans = document_zigzag_spans(docs, cp, rank)
    total = sum(docs)
    columns = _span_columns(spans, ids.device)
    local_columns = columns.clamp_max(length - 1)
    shifted = batch.target_ids is None
    label_columns = columns + 1 if shifted else columns
    pad = label_columns >= length
    label_columns = label_columns.clamp_max(length - 1)
    score_mask = (~pad).expand(ids.size(0), -1)
    if batch._score_mask is not None:
        score_mask = score_mask & batch._score_mask.index_select(1, label_columns)
    valid = score_mask
    if batch.loss_mask is not None and batch.loss_mask is not batch._score_mask:
        valid = valid & batch.loss_mask.index_select(1, label_columns)
    packed = batch.packed
    if packed is None:
        positions = local_columns.expand(ids.size(0), -1)
    else:
        positions = packed.position_ids.index_select(1, local_columns)
    local_ids = ids.index_select(1, local_columns)
    if total > length:
        local_ids.masked_fill_(columns >= length, pad_token_id)
    return {
        "input_ids": local_ids,
        "images": batch._images.shard(rank, columns) if batch._images else None,
        **_labels(
            ids.index_select(1, label_columns)
            if batch.target_ids is None
            else _select_columns(batch.target_ids, label_columns, pad, -100),
            score_mask,
            valid,
            explicit=not shifted,
        ),
        "aux": {
            k: _select_columns(v, label_columns, pad) for k, v in batch.aux.items()
        },
        "adapter_slots": batch._token_slots.index_select(1, local_columns)
        if batch._token_slots is not None
        else None,
        "context_parallel": ContextShard(
            context_group,
            positions,
            packed,
            spans[0][0],
            total,
            (total // cp,) * cp,
        ),
        "packed": None,
    }


def context_token_counts(
    batch: Microbatch,
    lengths: Sequence[int],
    cp: int,
    cp_rank: int,
) -> tuple[int, int, int]:
    """Count physical tokens, real tokens and document starts in this CP shard."""
    rows, length = batch.input_ids.shape
    if batch.packed is not None and cp > 1:
        physical = aligned_document_lengths(batch.packed.physical_lengths, 2 * cp)
        spans = iter(document_zigzag_spans(physical, cp, cp_rank))
        starts = accumulate(physical[:-1], initial=0)
        real = docs = 0
        for start, n in zip(starts, lengths, strict=True):
            for lo, hi in (next(spans), next(spans)):
                real += max(0, min(hi, start + n) - lo)
                docs += int(n > 0 and lo == start)
        return sum(physical) // cp, real, docs
    (physical_length,) = aligned_document_lengths((length,), 2 * cp if cp > 1 else 1)
    width = physical_length // cp
    spans = document_zigzag_spans((physical_length,), cp, cp_rank)
    starts = (
        accumulate(batch.packed.physical_lengths[:-1], initial=0)
        if batch.packed is not None
        else repeat(0, rows)
    )
    real_tokens = documents = 0
    for start, n in zip(starts, lengths, strict=True):
        for lo, hi in spans:
            real_tokens += max(0, min(hi, start + n) - max(lo, start))
            documents += int(n > 0 and lo <= start < hi)
    return rows * width, real_tokens, documents


@dataclass(frozen=True)
class StepResult:
    """Loss and target count are global over all training ranks. Timings are local milliseconds."""

    loss: float
    grad_norm: float
    target_tokens: int
    forward_ms: float
    backward_ms: float
    optimizer_ms: float
    total_ms: float


def _loss_sum(output: Tensor, batch: dict, head_chunk_size: int) -> Tensor:
    ids = batch["input_ids"]
    targets = batch["target_ids"]
    if head_chunk_size:
        if output.shape != targets.shape:
            raise ValueError(
                "chunked model must return one next-token log probability per target"
            )
        losses = -output
    else:
        logits = output
        if logits.ndim != 3 or logits.shape[:2] != ids.shape:
            raise ValueError("model must return logits [B, S, vocab]")
        predictions = logits[:, : targets.size(1)].reshape(-1, logits.size(-1)).float()
        if targets.ndim == 3:
            labels = targets.flatten(0, 1).clamp_min(0)
            losses = -predictions.log_softmax(-1).gather(1, labels).view_as(targets)
        else:
            losses = F.cross_entropy(
                predictions, targets.reshape(-1), reduction="none"
            ).view_as(targets)
    mask = batch["target_mask"]
    if mask is not None:
        losses = losses.masked_fill(~mask, 0)
    return losses.sum()


class _Clock:
    """CUDA event intervals on the training stream, or wall time on CPU."""

    def __init__(self, device: torch.device) -> None:
        self.intervals = defaultdict(list)
        self.stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )

    def mark(self) -> float | torch.cuda.Event:
        if self.stream is None:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def sync(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    @contextmanager
    def measure(self, phase: str) -> Generator[None]:
        start = self.mark()
        yield
        self.intervals[phase].append((start, self.mark()))

    @contextmanager
    def trace(self, phase: str) -> Generator[None]:
        with torch.profiler.record_function(f"loom.{phase}"), self.measure(phase):
            yield

    def elapsed_ms(self, phase: str) -> float:
        intervals = self.intervals[phase]
        if self.stream is None:
            return sum((end - start) * 1000 for start, end in intervals)
        return sum(start.elapsed_time(end) for start, end in intervals)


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


def _validate_inputs(
    model: nn.Module,
    batches: Sequence[Microbatch],
    group: dist.ProcessGroup | None,
    *,
    count: Tensor | int = 0,
    length: int = 0,
    cap: int | None = None,
) -> int:
    """Reject invalid requests on every rank before model collectives or GPU indexing."""
    adapters = getattr(model, "lora_adapters", ())
    invalid = (
        _invalid_adapter_slots(batches, adapters)
        if adapters
        else any(b.adapter_slots is not None for b in batches)
    )
    vocab = getattr(model, "vocab_size", None)
    # Piggyback on the standalone step's target-count reduction.
    status = batches[0].input_ids.new_tensor(
        [0, invalid, cap is not None and length > cap, 0, 0]
    )
    status[0] = count
    for batch in batches:
        ids = batch.input_ids
        if vocab is not None:
            status[3] += ((ids < 0) | (ids >= vocab)).any()
            if (targets := batch.target_ids) is not None:
                status[3] += (
                    (targets != -100) & ((targets < 0) | (targets >= vocab))
                ).any()
        if batch._images is not None:
            status[4] += batch._images.invalid_for(model, ids)
    if group is not None:
        dist.all_reduce(status, group=group)
    total, invalid, over, bad_ids, bad_images = status.tolist()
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
    return total


def _chunk_callback(
    batch: dict[str, Any], chunk_fn: Callable[[Tensor, dict], Tensor]
) -> Callable[[Tensor, slice], Tensor]:
    """Bind local prediction rows once, before checkpointing the projection."""
    width = batch["target_ids"].size(1)
    fields = {
        key: value[:, :width].flatten(0, 1)
        if (value := batch[key]) is not None
        else None
        for key in (
            "input_ids",
            "adapter_slots",
            "target_ids",
            "score_mask",
            "target_mask",
        )
    }
    aux = {k: v.flatten(0, 1) for k, v in batch["aux"].items()}

    def evaluate(logits: Tensor, rows: slice) -> Tensor:
        chunk = {k: v[rows] if v is not None else None for k, v in fields.items()}
        chunk["aux"] = {k: v[rows] for k, v in aux.items()}
        return chunk_fn(logits, chunk)

    return evaluate


def _forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    head_chunk_size: int,
    *,
    loss_scale: float | None = None,
    chunk_fn: Callable[[Tensor, dict], Tensor] | None = None,
) -> Tensor:
    """Score local targets, optionally folding the SFT loss into each head chunk."""
    kwargs: dict[str, Any] = (
        {"head_chunk_size": head_chunk_size} if head_chunk_size else {}
    )
    if chunk_fn is not None:
        if not head_chunk_size:
            raise ValueError("chunk_fn requires a positive head_chunk_size")
        kwargs["logits_fn"] = _chunk_callback(batch, chunk_fn)
    if loss_scale is not None:
        kwargs.update(loss_scale=loss_scale, target_mask=batch["target_mask"])
    if batch["context_parallel"] is not None:
        kwargs["context_parallel"] = batch["context_parallel"]
    if head_chunk_size and batch["target_ids"].size(1) == batch["input_ids"].size(1):
        kwargs["target_ids"] = batch["target_ids"]
    if batch["packed"] is not None:
        kwargs["packed"] = batch["packed"]
    if batch["adapter_slots"] is not None:
        kwargs["adapter_slots"] = batch["adapter_slots"]
    if batch.get("images") is not None:
        kwargs["images"] = batch["images"]
    output = model(batch["input_ids"], **kwargs)
    if head_chunk_size and loss_scale is None and batch["score_mask"] is not None:
        mask = batch["score_mask"]
        if chunk_fn is not None:
            # Custom features can have any trailing shape. Suppress invalid
            # positions here and let the objective mask individual candidates.
            if mask.ndim == 3:
                mask = mask.any(-1)
            mask = mask.view(*mask.shape, *([1] * (output.ndim - 2)))
        output = output.masked_fill(~mask, 0)
    return output


def _sft_objective(
    model: nn.Module, batch: dict[str, Any], head_chunk_size: int, scale: float
) -> tuple[Tensor, Tensor]:
    chunked_sft = (
        head_chunk_size > 0
        and batch["target_ids"].ndim == 2
        and getattr(model, "supports_chunked_sft", False)
    )

    output = _forward_batch(
        model, batch, head_chunk_size, loss_scale=scale if chunked_sft else None
    )
    if chunked_sft:
        return output, output.detach() / scale
    loss_sum = _loss_sum(output, batch, head_chunk_size)
    return loss_sum * scale, loss_sum.detach()


@_deterministic_training()
def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: Sequence[Microbatch],
    *,
    head_chunk_size: int | None = None,
    context_group: dist.ProcessGroup | None = None,
    trace_phases: bool = False,
    phase_observer: Callable[[str], AbstractContextManager] | None = None,
) -> StepResult:
    """Accumulate one gradient per valid target and take one optimizer step.

    All contributing ranks must enter the step with the same positive number of
    microbatches. Counts and sequence lengths may differ, including zero
    selected targets on some ranks. Inputs must already be on the model device.
    CP presets chunk the vocabulary projection by default. Zero selects full logits.
    CP ranks receive identical logical microbatches within each context group.
    Configure EP and FSDP before training_optimizer, which also registers replicas.
    """
    if len(microbatches) == 0:
        raise ValueError("a step requires at least one microbatch")
    if isinstance(model, DistributedDataParallel):
        # Its token counts would stay local while the wrapper averages gradients.
        raise TypeError(
            "Loom reduces replica gradients itself. Give training_optimizer "
            "and train_step the model, not a DistributedDataParallel wrapper"
        )
    device = microbatches[0].input_ids.device
    if any(batch.input_ids.device != device for batch in microbatches):
        raise ValueError("all microbatches must be on the same device")
    group = _training_group(model)
    if head_chunk_size is None:
        head_chunk_size = (
            getattr(model, "cp_head_chunk_size", 0) if context_group is not None else 0
        )
    if head_chunk_size < 0:
        raise ValueError("head_chunk_size must be nonnegative")
    world_size = dist.get_world_size(group) if group is not None else 1
    if context_group is not None and dist.get_world_size(context_group) > 1:
        if group is None or not set(
            dist.get_process_group_ranks(context_group)
        ).issubset(dist.get_process_group_ranks(group)):
            raise ValueError(
                "context-parallel training requires a training group covering every context rank"
            )
    microbatches, _ = _order_step_documents(model, microbatches, context_group)
    batches = [
        prepare_microbatch(
            batch,
            context_group,
            pad_token_id=getattr(model, "pad_token_id", 0),
        )
        for batch in microbatches
    ]
    clock = _Clock(device)
    clock.sync()  # Exclude prior work such as input preparation.
    start = perf_counter()
    count = sum(
        batch["target_mask"].sum()
        if batch["target_mask"] is not None
        else batch["target_ids"].numel()
        for batch in batches
    )
    target_tokens = _validate_inputs(model, microbatches, group, count=count)
    if target_tokens == 0:
        raise ValueError(
            "an optimizer step needs at least one selected next-token target"
        )

    # FSDP and the local reducer both average over the full training group.
    scale = world_size / target_tokens
    timer = clock.trace if trace_phases else clock.measure
    if phase_observer is not None:

        @contextmanager
        def measure(phase: str) -> Generator[None]:
            with timer(phase), phase_observer(phase):
                yield
    else:
        measure = timer

    optimizer.zero_grad(set_to_none=True)
    losses = []
    for i, batch in enumerate(batches):
        last = i + 1 == len(batches)
        with nullcontext() if last else _accumulate_gradients(model):
            with measure("forward"):
                loss, value = _sft_objective(model, batch, head_chunk_size, scale)
            with measure("backward"):
                loss.backward()
        losses.append(value)
    with measure("optimizer"):
        parameters = [
            p
            for g in optimizer.param_groups
            for p in g["params"]
            if p.requires_grad or p.grad is not None
        ]
        norm = _reduce_and_clip(model, [parameters], {0: 1.0}).get(0)
        grad_norm = norm.item() if norm is not None else 0.0
        if not math.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite gradients in standalone training step")
        optimizer.step()
    clock.sync()
    total_ms = (perf_counter() - start) * 1000
    # Metric-only collectives and host logging belong outside the step timing.
    loss_total = torch.stack(losses).sum()
    if group is not None:
        dist.all_reduce(loss_total, group=group)
    return StepResult(
        loss=loss_total.item() / target_tokens,
        grad_norm=grad_norm,
        target_tokens=target_tokens,
        forward_ms=clock.elapsed_ms("forward"),
        backward_ms=clock.elapsed_ms("backward"),
        optimizer_ms=clock.elapsed_ms("optimizer"),
        total_ms=total_ms,
    )
