"""A PP=1 step runner and its token-normalized causal LM benchmark objective."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence, Sized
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
from torch.utils.checkpoint import checkpoint

from .kernels.cp_layout import aligned_document_lengths, document_zigzag_spans
from .parallelism import ContextShard, ExpertParallel, expert_shards


def _training_group(model: nn.Module) -> dist.ProcessGroup | None:
    if isinstance(model, DistributedDataParallel):
        if getattr(model.module, "expert_parallel", None) is not None:
            raise ValueError("expert-parallel models must be optimized without DDP")
        return model.process_group
    if (
        isinstance(model, FSDPModule)
        or getattr(model, "expert_parallel", None) is not None
    ):
        return dist.group.WORLD
    return None


def _synchronize_local_gradients(
    parameters: list[nn.Parameter],
    sharded: set[nn.Parameter],
    ep: ExpertParallel | None,
) -> None:
    """Match DDP's world average while summing each expert shard only with its copies."""
    if not parameters:
        return
    device = parameters[0].device
    active = torch.tensor(
        [p.grad is not None for p in parameters], dtype=torch.int32, device=device
    )
    dist.all_reduce(active, op=dist.ReduceOp.MAX)
    replicated_grads, shard_grads = [], []
    for parameter, used in zip(parameters, active.tolist(), strict=True):
        # AdamW must skip a completely inactive adapter. If any rank used this
        # logical parameter, an empty shard participates with a zero gradient.
        if not used:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        (shard_grads if parameter in sharded else replicated_grads).append(
            parameter.grad
        )

    world_size = dist.get_world_size()
    for grads, group in (
        (replicated_grads, dist.group.WORLD),
        (shard_grads, ep.replica_group if ep else None),
    ):
        if not grads:
            continue
        if group is None:
            # Routed backward already accumulated every source in this EP group.
            torch._foreach_div_(grads, world_size)
            continue
        for bucket in torch._utils._take_tensors(grads, 25 * 1024 * 1024):
            flat = torch._utils._flatten_dense_tensors(bucket)
            dist.all_reduce(flat, group=group)
            flat.div_(world_size)
            torch._foreach_copy_(
                bucket, torch._utils._unflatten_dense_tensors(flat, bucket)
            )


@dataclass
class StepMetrics:
    grad_norm: float
    extra_metrics: dict[str, float] = field(default_factory=dict)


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
    if isinstance(model, DistributedDataParallel):
        with model.no_sync():
            yield
    elif isinstance(model, FSDPModule) and getattr(model, "num_adapters", 0):
        # Deferred reduction keeps the unsharded gradients alive. For full
        # training, reduce-scatter every backward to bound that memory instead.
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        yield


class StepRunner:
    """Miles-compatible runner. The caller owns the objective and its normalization."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        *,
        forward_fn: Callable[[nn.Module, dict], Tensor],
        measure_phase: Callable[[str], AbstractContextManager] = nullcontext,
    ) -> None:
        self.model = model
        _training_group(model)  # Reject DDP around an already-sharded model.
        self.optimizer = optimizer
        self.forward_fn = forward_fn
        self._measure = measure_phase

    @torch.no_grad()
    @_deterministic_training()
    def forward_only_step(
        self, batches: Iterable[dict], compute: Callable[[Tensor, dict], dict]
    ) -> list:
        return [compute(self.forward_fn(self.model, batch), batch) for batch in batches]

    @_deterministic_training()
    def forward_backward_step(
        self,
        batches: Iterable[dict],
        loss_closure: Callable[[Tensor, dict], tuple[Tensor, dict]],
    ) -> list[dict]:
        # A Miles actor may yield a batch from inside a profiler/replay scope.
        # Only defer synchronization when the last batch is known without lookahead.
        size = len(batches) if isinstance(batches, Sized) else 0
        logs = []
        for i, batch in enumerate(batches):
            with _accumulate_gradients(self.model) if i + 1 < size else nullcontext():
                with self._measure("forward"):
                    loss, log = loss_closure(self.forward_fn(self.model, batch), batch)
                with self._measure("backward"):
                    loss.backward()
            logs.append(log)
        return logs

    def zero_grad(self) -> None:
        if self.optimizer is None:
            raise RuntimeError("zero_grad requires an optimizer")
        self.optimizer.zero_grad(set_to_none=True)

    @_deterministic_training()
    def apply_step(self, *, max_grad_norm: float = 0.0) -> StepMetrics:
        """Reduce accumulated EP gradients, measure the logical norm and update weights."""
        if self.optimizer is None:
            raise RuntimeError("apply_step requires an optimizer")
        with self._measure("optimizer"):
            parameters = [
                p
                for group in self.optimizer.param_groups
                for p in group["params"]
                if p.requires_grad or p.grad is not None
            ]
            ep = getattr(self.model, "expert_parallel", None)
            fsdp = isinstance(self.model, FSDPModule)
            sharded = expert_shards(self.model) if ep else set()
            if ep or fsdp:
                # FSDP has already reduced its DTensor gradients in backward.
                local = [p for p in parameters if not isinstance(p, DTensor)]
                _synchronize_local_gradients(local, sharded, ep)

            # Count one copy of every shard. EP groups and FSDP groups may
            # intersect, so use a world reduction when both are present.
            group = dist.group.WORLD if fsdp else ep.group if ep else None
            rank = dist.get_rank(group) if group is not None else 0
            ep_size = ep.group.size() if ep else 1
            norms = []
            for p in parameters:
                grad = p.grad
                if grad is None:
                    continue
                if isinstance(grad, DTensor):
                    mesh = grad.device_mesh
                    if mesh.ndim == 2 and mesh.get_local_rank(0) != 0:
                        continue
                    grad = grad.to_local()
                elif rank >= (ep_size if p in sharded else 1):
                    continue
                if grad.is_sparse:
                    grad = grad.coalesce().values()
                dtype = torch.promote_types(grad.dtype, torch.float32)
                norm = torch.linalg.vector_norm(grad, dtype=dtype)
                norms.append(norm.to(parameters[0].device))
            total_norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else None
            if group is not None and parameters:
                square = (
                    total_norm.double().square()
                    if total_norm is not None
                    else torch.zeros(
                        (), dtype=torch.float64, device=parameters[0].device
                    )
                )
                dist.all_reduce(square, group=group)
                total_norm = square.sqrt()
            if max_grad_norm > 0 and total_norm is not None:
                # The norm includes each logical parameter once. Apply the
                # same scale to all local replicas, EP shards and DTensors.
                grads = [
                    p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                    for p in parameters
                    if p.grad is not None
                ]
                if grads:
                    scale = (max_grad_norm / (total_norm + 1e-6)).clamp(max=1.0)
                    torch._foreach_mul_(grads, scale)
            self.optimizer.step()
            grad_norm = total_norm.item() if total_norm is not None else 0.0
        return StepMetrics(grad_norm)


@dataclass(frozen=True)
class PackedDocuments:
    """Offsets include right padding within each independent document."""

    physical_lengths: tuple[int, ...]
    position_ids: Tensor
    cu_seqlens: Tensor
    real_lengths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.real_lengths:
            object.__setattr__(self, "real_lengths", self.physical_lengths)
        if len(self.real_lengths) != len(self.physical_lengths) or any(
            not 0 <= n <= width
            for n, width in zip(self.real_lengths, self.physical_lengths)
        ):
            raise ValueError(
                "each packed document needs a real length within its physical width"
            )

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
        offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
        return cls(
            lengths,
            positions.unsqueeze(0).to(device),
            offsets.to(device),
            tuple(real_lengths) if real_lengths is not None else lengths,
        )


@dataclass(frozen=True)
class Microbatch:
    """Independent rows or one packed row, with optional per-document or per-token adapter slots."""

    input_ids: Tensor
    loss_mask: Tensor | None = None
    packed: PackedDocuments | None = None
    adapter_slots: Tensor | None = None
    _slot_bounds: tuple[tuple[int, int], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _decreasing_slots: bool = field(
        default=False, init=False, repr=False, compare=False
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
        if self.packed is not None:
            positions = self.packed.position_ids
            if (
                ids.size(0) != 1
                or positions.shape != ids.shape
                or positions.device != ids.device
            ):
                raise ValueError("packed positions must match the single input row")
            # A document's first ID is never predicted by the preceding document.
            valid = positions.ne(0)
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
            document_ids = slots if slots.ndim == 1 else None
            if slots.ndim == 1:
                if self.packed is None and slots.numel() == ids.size(0):
                    slots = slots[:, None].expand_as(ids)
                elif self.packed is not None and slots.numel() == len(
                    self.packed.physical_lengths
                ):
                    lengths = slots.new_tensor(
                        self.packed.physical_lengths, dtype=torch.long
                    )
                    slots = slots.repeat_interleave(
                        lengths, output_size=ids.numel()
                    ).view_as(ids)
            if slots.shape != ids.shape:
                raise ValueError(
                    "expected one adapter slot per document or per input token"
                )
            if document_ids is not None:
                values = document_ids.tolist()
                bounds = tuple((slot, slot) for slot in values)
            else:
                widths = (
                    self.packed.physical_lengths
                    if self.packed
                    else (ids.size(1),) * ids.size(0)
                )
                ends = torch.tensor(list(accumulate(widths)), device=ids.device)
                starts = ends - ends.new_tensor(widths)
                flat = slots.reshape(-1)
                decreases = flat[1:] < flat[:-1]
                # Across document boundaries, the sampler can present any order.
                decreases[starts[1:] - 1] = False
                values = torch.cat(
                    (flat[starts], flat[ends - 1], decreases.any().view(1))
                ).tolist()
                object.__setattr__(self, "_decreasing_slots", bool(values[-1]))
                n = len(widths)
                bounds = tuple(zip(values[:n], values[n:-1], strict=True))
            if any(start < 0 for start, _ in bounds):
                raise ValueError("adapter slots must be nonnegative")
            object.__setattr__(self, "_slot_bounds", bounds)
            object.__setattr__(self, "adapter_slots", slots)


def context_shard_widths(length: int, cp: int, balance_causal: bool) -> tuple[int, ...]:
    """Physical token columns owned by each rank after preparing the row."""
    if balance_causal and cp > 1:
        # A dense sequence is a single document.
        width = 2 * ((length + 2 * cp - 1) // (2 * cp))
        return (width,) * cp
    # Give every CP rank work, including for an input shorter than the mesh.
    width, extras = divmod(max(length, cp), cp)
    return (width + 1,) * extras + (width,) * (cp - extras)


def _context_spans(
    widths: tuple[int, ...], rank: int, balance_causal: bool
) -> tuple[tuple[int, int], ...]:
    cp = len(widths)
    if balance_causal and cp > 1:
        return document_zigzag_spans((sum(widths),), cp, rank)
    start = sum(widths[:rank])
    return ((start, start + widths[rank]),)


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
    # Map every padded column to a source token. A new pad inherits its
    # document's last adapter slot and a valid (possibly already clipped) position.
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
            F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0)),
            packed.real_lengths,
        ),
        batch.adapter_slots.index_select(1, columns)
        if batch.adapter_slots is not None
        else None,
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


def balances_causal_shards(model: nn.Module) -> bool:
    module = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(module, "supports_zigzag_cp", False)


def prepare_microbatch(
    batch: Microbatch,
    context_group: dist.ProcessGroup | None,
    *,
    balance_causal: bool = False,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Align the next-token labels globally, then slice the columns owned by this rank."""
    if context_group is None or dist.get_world_size(context_group) == 1:
        return {
            "input_ids": batch.input_ids,
            "target_ids": batch.input_ids[:, 1:],
            "target_mask": batch.loss_mask[:, 1:]
            if batch.loss_mask is not None
            else None,
            "packed": batch.packed,
            "adapter_slots": batch.adapter_slots,
            "context_parallel": None,
        }
    cp = dist.get_world_size(context_group)
    if batch.packed is not None and balance_causal:
        batch = _align_packed_batch(batch, 2 * cp, pad_token_id)
    ids = batch.input_ids
    length = ids.size(1)
    widths = context_shard_widths(length, cp, balance_causal)
    rank = dist.get_rank(context_group)
    spans = (
        document_zigzag_spans(batch.packed.physical_lengths, cp, rank)
        if batch.packed is not None and balance_causal
        else _context_spans(widths, rank, balance_causal)
    )
    columns = _span_columns(spans, ids.device)
    local_columns = columns.clamp_max(length - 1)
    next_columns = (columns + 1).clamp_max(length - 1)
    valid = (columns + 1 < length).expand(ids.size(0), -1)
    if batch.loss_mask is not None:
        valid = valid & batch.loss_mask.index_select(1, next_columns)
    packed = batch.packed
    if packed is None:
        positions = local_columns.expand(ids.size(0), -1)
    else:
        positions = packed.position_ids.index_select(1, local_columns)
        padding = sum(widths) - length
        if padding:
            # A contiguous pack shorter than the CP mesh receives extra
            # tail positions so every rank can participate in the exchange.
            lengths = (
                *packed.physical_lengths[:-1],
                packed.physical_lengths[-1] + padding,
            )
            packed = PackedDocuments.from_lengths(
                lengths, ids.device, real_lengths=packed.real_lengths
            )
    local_ids = ids.index_select(1, local_columns)
    if sum(widths) > length:
        local_ids.masked_fill_(columns >= length, pad_token_id)
    return {
        "input_ids": local_ids,
        "target_ids": ids.index_select(1, next_columns),
        "target_mask": valid,
        "adapter_slots": batch.adapter_slots.index_select(1, local_columns)
        if batch.adapter_slots is not None
        else None,
        "context_parallel": ContextShard(
            context_group,
            positions,
            packed,
            spans[0][0],
            sum(widths),
            widths,
            "zigzag" if balance_causal else "contiguous",
        ),
        "packed": None,
    }


def context_token_counts(
    batch: Microbatch,
    lengths: Sequence[int],
    cp: int,
    cp_rank: int,
    *,
    balance_causal: bool = False,
) -> tuple[int, int, int]:
    """Count physical tokens, real tokens and document starts in this CP shard."""
    rows, length = batch.input_ids.shape
    if batch.packed is not None and balance_causal and cp > 1:
        physical = aligned_document_lengths(batch.packed.physical_lengths, 2 * cp)
        spans = iter(document_zigzag_spans(physical, cp, cp_rank))
        starts = accumulate(physical[:-1], initial=0)
        real = docs = 0
        for start, n in zip(starts, lengths, strict=True):
            for lo, hi in (next(spans), next(spans)):
                real += max(0, min(hi, start + n) - lo)
                docs += int(n > 0 and lo == start)
        return sum(physical) // cp, real, docs
    widths = context_shard_widths(length, cp, balance_causal)
    width = widths[cp_rank]
    spans = _context_spans(widths, cp_rank, balance_causal)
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


class _ChunkedSFTLoss(torch.autograd.Function):
    """Compute each head VJP while its logits are live, before visiting the next chunk."""

    @staticmethod
    def forward(
        ctx: Any,
        states: Tensor,
        targets: Tensor,
        chunk_size: int | tuple[int, ...],
        project: Callable,
        routes: Iterator,
        scale: float,
        *params: Tensor,
    ) -> Tensor:
        from .tracing import operator_range

        total = states.new_zeros((), dtype=torch.float32)
        dx = torch.empty_like(states)
        grads: list[Tensor | None] = [None] * len(params)
        for rows, labels, dest in zip(
            states.split(chunk_size),
            targets.flatten().split(chunk_size),
            dx.split(chunk_size),
            strict=True,
        ):
            # Detaching here keeps the decoder graph intact for a single backward.
            with torch.enable_grad(), operator_range("head.forward"):
                x = rows.detach().requires_grad_()
                loss = -project(x, labels, next(routes)).sum()
                scaled_loss = loss * scale
            with operator_range("head.backward"):
                total.add_(loss.detach())
                drows, *chunk_grads = torch.autograd.grad(
                    scaled_loss, (x, *params), allow_unused=True
                )
                dest.copy_(drows)
                for i, grad in enumerate(chunk_grads):
                    if grad is not None:
                        if (accumulated := grads[i]) is None:
                            grads[i] = grad
                        else:
                            accumulated.add_(grad)
        # Keep the actual parameter accumulation and DDP hooks in the outer graph.
        ctx.save_for_backward(dx, *grads)
        return total * scale

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, upstream: Tensor) -> tuple[Tensor | None, ...]:
        dx, *grads = ctx.saved_tensors
        return (
            dx * upstream,
            None,
            None,
            None,
            None,
            None,
            *(g * upstream if g is not None else None for g in grads),
        )


def chunked_target_logprobs(
    hidden: Tensor,
    lm_head: nn.Module,
    input_ids: Tensor,
    head_chunk_size: int,
    *,
    target_ids: Tensor | None = None,
    loss_scale: float | None = None,
    target_mask: Tensor | None = None,
) -> Tensor:
    """Return per-target logprobs, or a normalized scalar for a known SFT objective."""
    if head_chunk_size <= 0:
        raise ValueError("head_chunk_size must be positive")
    backend = getattr(lm_head, "loom_head_backend", "eager")
    if backend == "fused":
        if loss_scale is not None:
            raise ValueError("the frozen fused head returns per-target logprobs")
        from .kernels.head import frozen_target_logprobs

        return frozen_target_logprobs(
            hidden, lm_head, input_ids, head_chunk_size, target_ids=target_ids
        )

    targets = input_ids[:, 1:] if target_ids is None else target_ids
    if target_mask is not None:
        if loss_scale is None:
            raise ValueError("target_mask requires an SFT loss scale")
        targets = targets.masked_fill(~target_mask, -100)
    if backend in ("quack", "combined"):
        if (
            targets.dtype not in (torch.int32, torch.int64)
            or targets.device != hidden.device
        ):
            raise ValueError(
                "head targets must be int32 or int64 on the hidden-state device"
            )
        vocab_size = getattr(lm_head, "out_features")
        torch._assert_async(
            ((targets == -100) | ((targets >= 0) & (targets < vocab_size))).all(),
            "invalid target for the LM head",
        )
    states = (hidden[:, :-1] if target_ids is None else hidden).reshape(
        -1, hidden.size(-1)
    )

    from .layers.adapter_routing import (
        AdapterRouting,
        current_adapter_routing,
        use_adapter_routing,
    )
    from .layers.linear import LoRALinear

    routing = current_adapter_routing() if isinstance(lm_head, LoRALinear) else None
    if routing is not None and target_ids is None:
        routing = routing.without_last_column(input_ids.size(1))
    if backend == "quack":
        from quack.cross_entropy import cross_entropy

    def project_linear(
        rows: Tensor, labels: Tensor, route: AdapterRouting | None
    ) -> Tensor:
        # Autograd replays this function after the model forward's context has exited.
        with use_adapter_routing(route):
            logits = lm_head(rows)
            if backend == "quack":
                return -cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                    inplace_backward=loss_scale is not None,
                )
            return -F.cross_entropy(logits.float(), labels, reduction="none")

    if backend == "combined":
        from .layers.head import CombinedHead

        widths: int | tuple[int, ...] = head_chunk_size
        if targets.numel() != states.size(0):
            raise ValueError("combined head requires one target per hidden-state row")
        project = CombinedHead(lm_head, states)
        # Split on adapter boundaries too, so each VJP needs only one packed weight.
        routes: Iterator[int] = repeat(0)
        if routing is not None:
            chunks = [
                (slot, min(head_chunk_size, stop - i))
                for slot, start, stop in routing.spans
                for i in range(start, stop, head_chunk_size)
            ]
            widths = tuple(size for _, size in chunks)
            routes = (slot for slot, _ in chunks)
        return _project_chunks(
            states, targets, widths, project, routes, lm_head, loss_scale
        )

    linear_routes = (
        routing.chunks(head_chunk_size) if routing is not None else repeat(None)
    )
    return _project_chunks(
        states,
        targets,
        head_chunk_size,
        project_linear,
        linear_routes,
        lm_head,
        loss_scale,
    )


def _project_chunks[Route](
    states: Tensor,
    targets: Tensor,
    widths: int | tuple[int, ...],
    project: Callable[[Tensor, Tensor, Route], Tensor],
    routes: Iterator[Route],
    lm_head: nn.Module,
    loss_scale: float | None,
) -> Tensor:
    if loss_scale is not None:
        params = (p for p in lm_head.parameters() if p.requires_grad)
        return _ChunkedSFTLoss.apply(
            states, targets, widths, project, routes, loss_scale, *params
        )

    logprobs = []
    # A single SplitBackward joins chunk gradients. Independent slices would
    # each zero and accumulate a full hidden-state gradient in backward.
    for rows, labels in zip(
        states.split(widths),
        targets.reshape(-1).split(widths),
        strict=True,
    ):
        route = next(routes)
        if torch.is_grad_enabled():
            values = checkpoint(project, rows, labels, route, use_reentrant=False)
        else:
            values = project(rows, labels, route)
        logprobs.append(values)
    return torch.cat(logprobs).view_as(targets)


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
    module = model.module if isinstance(model, DistributedDataParallel) else model
    adapter_count = getattr(module, "num_adapters", None)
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
        alignment = 2 * cp if cp > 1 and balances_causal_shards(module) else 1
        return order_adapter_microbatches(
            microbatches,
            group=group,
            cp_alignment=alignment,
        )
    return microbatches, None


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
    Configure EP and FSDP before constructing the optimizer, or use DDP for replicas.
    """
    if len(microbatches) == 0:
        raise ValueError("a step requires at least one microbatch")
    device = microbatches[0].input_ids.device
    if any(batch.input_ids.device != device for batch in microbatches):
        raise ValueError("all microbatches must be on the same device")
    group = _training_group(model)
    module = model.module if isinstance(model, DistributedDataParallel) else model
    if head_chunk_size is None:
        head_chunk_size = (
            getattr(module, "cp_head_chunk_size", 0) if context_group is not None else 0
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
            balance_causal=balances_causal_shards(module),
            pad_token_id=getattr(module, "pad_token_id", 0),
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
    if group is not None:
        count = torch.as_tensor(count, dtype=torch.int64, device=device)
        dist.all_reduce(count, group=group)
    target_tokens = int(count)
    if target_tokens == 0:
        raise ValueError(
            "an optimizer step needs at least one selected next-token target"
        )

    # DDP, FSDP and the EP reducer all average over the full training group.
    scale = world_size / target_tokens
    chunked_sft = (
        head_chunk_size > 0
        and getattr(module, "supports_chunked_sft", False)
        and getattr(module.lm_head, "loom_head_backend", "eager") != "fused"
    )

    def forward(module: nn.Module, batch: dict[str, Any]) -> Tensor:
        kwargs = {"head_chunk_size": head_chunk_size} if head_chunk_size else {}
        if chunked_sft:
            kwargs.update(loss_scale=scale, target_mask=batch["target_mask"])
        if batch["context_parallel"] is not None:
            kwargs["context_parallel"] = batch["context_parallel"]
            if head_chunk_size:
                kwargs["target_ids"] = batch["target_ids"]
        if batch["packed"] is not None:
            kwargs["packed"] = batch["packed"]
        if batch["adapter_slots"] is not None:
            kwargs["adapter_slots"] = batch["adapter_slots"]
        return module(batch["input_ids"], **kwargs)

    def loss_closure(
        output: Tensor, batch: dict[str, Any]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if chunked_sft:
            return output, {"loss_sum": output.detach() / scale}
        loss_sum = _loss_sum(output, batch, head_chunk_size)
        return loss_sum * scale, {"loss_sum": loss_sum.detach()}

    timer = clock.trace if trace_phases else clock.measure
    if phase_observer is not None:

        @contextmanager
        def measure(phase: str) -> Generator[None]:
            with timer(phase), phase_observer(phase):
                yield
    else:
        measure = timer

    runner = StepRunner(
        model,
        optimizer,
        forward_fn=forward,
        measure_phase=measure,
    )
    runner.zero_grad()
    logs = runner.forward_backward_step(batches, loss_closure)
    metrics = runner.apply_step()
    clock.sync()
    total_ms = (perf_counter() - start) * 1000
    # Metric-only collectives and host logging belong outside the step timing.
    loss_total = torch.stack([log["loss_sum"] for log in logs]).sum()
    if group is not None:
        dist.all_reduce(loss_total, group=group)
    return StepResult(
        loss=loss_total.item() / target_tokens,
        grad_norm=metrics.grad_norm,
        target_tokens=target_tokens,
        forward_ms=clock.elapsed_ms("forward"),
        backward_ms=clock.elapsed_ms("backward"),
        optimizer_ms=clock.elapsed_ms("optimizer"),
        total_ms=total_ms,
    )
