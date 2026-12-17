"""Packed microbatches, gradient reduction and standalone SFT timing."""

from __future__ import annotations

import hashlib
import math
import secrets
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import accumulate, repeat
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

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

if TYPE_CHECKING:
    from .layers.adapter_routing import AdapterRouting
    from .layers.expert_gradients import ExpertGradients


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
def _invariant_matmul() -> Generator[None]:
    """Keep a single FP32 accumulation over K regardless of the BF16 row count."""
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

    def target_mask(self) -> Tensor:
        """Only predict real tokens with a predecessor in the same document."""
        if self.real_lengths == self.physical_lengths:
            mask = torch.ones_like(self.position_ids, dtype=torch.bool)
            return mask.scatter_(1, self.cu_seqlens[None, :-1], False)
        # RoPE positions may be clipped in padding, so use physical offsets.
        mask = torch.zeros(
            (1, sum(self.physical_lengths)), dtype=torch.bool, device="cpu"
        )
        start = 0
        for width, real in zip(self.physical_lengths, self.real_lengths, strict=True):
            mask[:, start + 1 : start + real] = True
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
        if not lengths or min(lengths) < 2 or sum(lengths) >= 2**31:
            raise ValueError(
                "packed documents require positive int32 offsets and at least two positions each"
            )
        positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths])
        return cls(
            lengths,
            positions.unsqueeze(0).to(device),
            real_lengths=tuple(real_lengths) if real_lengths is not None else lengths,
        )


def _document_key(document_id: str | int) -> int:
    """Stable across processes and distinct for strings and integers."""
    tagged = f"i{document_id:x}" if isinstance(document_id, int) else f"s{document_id}"
    digest = hashlib.blake2b(tagged.encode(), digest_size=8, person=b"loom.sr.doc")
    return int.from_bytes(digest.digest(), "little", signed=True)


@dataclass(frozen=True)
class Microbatch:
    """Independent rows or one packed row, with optional per-document adapters and images.

    Image offsets refer to real tokens within a document. Include a None entry
    for every text-only document in a mixed batch.

    Give each packed document or independent row a stable document ID to
    replay its stochastic rounding stream. Include the repetition in the ID
    for independent draws. Omitted IDs are sampled once at construction.
    """

    input_ids: Tensor
    loss_mask: Tensor | None = None
    packed: PackedDocuments | None = None
    adapter_slots: Tensor | None = None
    images: tuple[ImageFeatures | None, ...] | None = None
    document_ids: tuple[str | int, ...] | None = field(
        default=None, kw_only=True, repr=False
    )
    _document_keys: tuple[int, ...] = field(init=False, repr=False, compare=False)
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
        if (
            ids.ndim != 2
            or ids.size(0) == 0
            or ids.size(1) < 2
            or ids.dtype != torch.long
        ):
            raise ValueError(
                "input_ids must be int64 [batch, sequence] with B >= 1 and S >= 2"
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
            valid = self.packed.target_mask()
        widths = self.packed.physical_lengths if self.packed else None
        count = len(widths or ids)
        document_ids = self.document_ids
        if document_ids is None:
            # Resolve before sorting, splitting or padding. Copies made with
            # dataclasses.replace also retain the original document streams.
            document_ids = tuple(secrets.randbits(128) for _ in range(count))
            object.__setattr__(self, "document_ids", document_ids)
        elif (
            not isinstance(document_ids, tuple)
            or len(document_ids) != count
            or any(type(d) not in (str, int) for d in document_ids)
        ):
            raise ValueError("document_ids requires one string or integer per document")
        object.__setattr__(
            self, "_document_keys", tuple(map(_document_key, document_ids))
        )
        if self.images is not None:
            if len(self.images) != count:
                raise ValueError("Expected one image entry per document")
            if any(doc is not None for doc in self.images):
                images = ImageBatch.pack(self.images, ids, self.packed)
                object.__setattr__(self, "_images", images)
                if valid is None:
                    valid = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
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
            if slots.ndim != 1 or slots.numel() != count:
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
        document_ids=batch.document_ids,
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


def prepare_microbatch(
    batch: Microbatch,
    context_group: dist.ProcessGroup | None,
    *,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Align the next-token labels globally, then slice the columns owned by this rank."""
    if context_group is None or dist.get_world_size(context_group) == 1:
        return {
            "input_ids": batch.input_ids,
            "target_ids": batch.input_ids[:, 1:],
            "score_mask": batch._score_mask[:, 1:]
            if batch._score_mask is not None
            else None,
            "target_mask": batch.loss_mask[:, 1:]
            if batch.loss_mask is not None
            else None,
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
    next_columns = (columns + 1).clamp_max(length - 1)
    score_mask = (columns + 1 < length).expand(ids.size(0), -1)
    if batch._score_mask is not None:
        score_mask = score_mask & batch._score_mask.index_select(1, next_columns)
    valid = score_mask
    if batch.loss_mask is not None and batch.loss_mask is not batch._score_mask:
        valid = valid & batch.loss_mask.index_select(1, next_columns)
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
        "target_ids": ids.index_select(1, next_columns),
        "score_mask": score_mask,
        "target_mask": valid,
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


def _document_routing(
    module: nn.Module,
    batch: Microbatch,
    prepared: dict,
    context_group: dist.ProcessGroup | None,
) -> AdapterRouting | None:
    """Build one schedule for the whole decoder, including the expert peers."""
    if not getattr(module, "document_lora", False):
        return None
    from .layers.adapter_routing import AdapterRouting, ExpertDocuments

    degree = context_group.size() if context_group is not None else 1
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
        tuple(n // degree for n in packed.physical_lengths)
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
    rng = getattr(module, "rounding_rng", None) if torch.is_grad_enabled() else None
    keys = seed = None
    if rng is not None:
        keys = torch.tensor(batch._document_keys, dtype=torch.int64, device="cpu").to(
            ids.device, non_blocking=True
        )
        if context_group is not None:
            # CP peers share one weight draw per document. Only the
            # token position differs between their activation draws.
            wire = torch.cat((rng.seed_tensor()[None], keys))
            dist.broadcast(wire, group=context_group, group_src=0)
            seed, keys = wire[0], wire[1:]
    if ep is not None or hasattr(module, "expert_banks") or rng is not None:
        routing = replace(
            routing,
            experts=ExpertDocuments.prepare(
                routing,
                ep.group if ep is not None else None,
                degree,
                getattr(module, "num_adapters"),
                rounding_rng=rng,
                document_keys=keys,
                seed=seed,
                cp_rank=context_group.rank() if context_group is not None else 0,
            ),
        )
    return routing


class _DocumentGradients:
    """Keep local and expert-owner gradients ordered across microbatches."""

    def __init__(
        self, model: nn.Module, params: list[list[nn.Parameter]], cp: int, ep: int
    ) -> None:
        self.params = params
        self.experts: ExpertGradients | None = None
        if getattr(model, "document_lora", False) and cp % ep:
            from .layers.expert_gradients import ExpertGradients
            from .layers.expert_lora import ExpertLoRA

            # EP spans independent data sources. Expert owners also see
            # documents from remote packs, unlike the dense projections.
            experts = {
                p
                for m in model.modules()
                if isinstance(m, ExpertLoRA)
                for p in m.parameters(recurse=False)
            }
            self.params = [[p for p in slot if p not in experts] for slot in params]
            self.experts = ExpertGradients(
                [[p for p in slot if p in experts] for slot in params]
            )

    @contextmanager
    def batch(self, batch: dict, routing: AdapterRouting | None) -> Generator[dict]:
        if routing is None:
            yield batch
            return
        with routing.accumulate_documents(self.params) as route:
            if self.experts is None:
                yield dict(batch, adapter_slots=route)
                return
            schedule = route.experts
            assert schedule is not None
            sources = tuple(
                tuple(slot for slot, _ in docs) for docs in schedule.sources
            )
            with self.experts.accumulate(sources) as weights:
                route = replace(route, experts=replace(schedule, weights=weights))
                yield dict(batch, adapter_slots=route)


def _moe_replay(model: nn.Module) -> AbstractContextManager[None]:
    """Lease the shared graph pool for one complete training microbatch."""
    graphs = getattr(model, "_moe_graphs", None)
    if graphs is None or not model.training:
        return nullcontext()
    return graphs.activate()


def _forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    head_chunk_size: int,
    *,
    loss_scale: float | None = None,
) -> Tensor:
    """Score local targets, optionally folding the SFT loss into each head chunk."""
    kwargs: dict[str, Any] = (
        {"head_chunk_size": head_chunk_size} if head_chunk_size else {}
    )
    if loss_scale is not None:
        kwargs.update(loss_scale=loss_scale, target_mask=batch["target_mask"])
    if batch["context_parallel"] is not None:
        kwargs["context_parallel"] = batch["context_parallel"]
        if head_chunk_size:
            kwargs["target_ids"] = batch["target_ids"]
    if batch["packed"] is not None:
        kwargs["packed"] = batch["packed"]
    if batch["adapter_slots"] is not None:
        kwargs["adapter_slots"] = batch["adapter_slots"]
    if batch.get("images") is not None:
        kwargs["images"] = batch["images"]
    output = model(batch["input_ids"], **kwargs)
    if head_chunk_size and loss_scale is None and batch["score_mask"] is not None:
        output = output.masked_fill(~batch["score_mask"], 0)
    return output


def _sft_objective(
    model: nn.Module, batch: dict[str, Any], head_chunk_size: int, scale: float
) -> tuple[Tensor, Tensor]:
    chunked_sft = head_chunk_size > 0 and getattr(model, "supports_chunked_sft", False)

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

    documents = None
    if getattr(model, "document_lora", False):
        from .adapters import parameters_by_slot

        ep = getattr(model, "expert_parallel", None)
        documents = _DocumentGradients(
            model,
            parameters_by_slot(model, optimizer),
            context_group.size() if context_group is not None else 1,
            ep.group.size() if ep is not None else 1,
        )
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for i, batch in enumerate(batches):
        last = i + 1 == len(batches)
        routing = _document_routing(model, microbatches[i], batch, context_group)
        with (
            nullcontext() if last else _accumulate_gradients(model),
            _invariant_matmul()
            if documents is not None and device.type == "cuda"
            else nullcontext(),
            _moe_replay(model),
            (
                documents.batch(batch, routing)
                if documents is not None
                else nullcontext(batch)
            ) as model_batch,
        ):
            with measure("forward"):
                loss, value = _sft_objective(model, model_batch, head_chunk_size, scale)
            with measure("backward"):
                loss.backward()
        # Release AccumulateGrad before the next forward. The shared expert
        # projections switch streams when crossing the graph size limit.
        del loss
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
