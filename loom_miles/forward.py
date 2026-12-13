"""Text-only forward callback for Miles' torch-native StepRunner."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from itertools import accumulate

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.engine import PackedDocuments
from loom.kernels.attention.cp_exchange import _exchange
from loom.kernels.attention.cp_layout import aligned_document_lengths
from loom.models.gpt_oss import GptOss
from loom.models.inkling2 import Inkling2
from loom.models.qwen3_5.model import Qwen3_5
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.parallelism import ContextShard


def _context_shard(
    batch: dict, tokens: Tensor, group: dist.ProcessGroup
) -> ContextShard:
    """Miles already sliced tokens and positions. Its THD offsets are global."""
    size = group.size()
    if (
        tokens.size(0) != 1
        or batch.get("cu_seqlens_host") is None
        or batch.get("position_ids") is None
        or batch.get("cu_seqlens") is None
        or batch.get("adapter_slots") is not None
    ):
        raise ValueError("Loom CP requires single-policy zigzag THD with positions")
    lengths = tuple(batch["total_lengths"])
    # Each document is padded before splitting into two chunks per rank.
    # Miles may also append an independent, fully masked alignment segment.
    block = 2 * size
    widths = aligned_document_lengths(lengths, block)
    total = tokens.size(1) * size
    tail = total - sum(widths)
    if tail > 0:
        widths += (tail,)
        lengths += (0,)
    if (
        tail < 0
        or tail % block
        or tuple(batch["cu_seqlens_host"]) != tuple(accumulate(widths, initial=0))
    ):
        raise ValueError(
            "Expected globally aligned zigzag THD offsets and an even local token count"
        )
    positions = batch["position_ids"].to(tokens.device)
    packed = PackedDocuments(
        widths, positions, batch["cu_seqlens"].to(tokens.device), lengths
    )
    return ContextShard(
        group=group,
        position_ids=positions,
        packed=packed,
        start=group.rank() * (widths[0] // block),
        global_length=total,
        sequence_lengths=(tokens.size(1),) * size,
        sequence_layout="zigzag",
    )


@contextmanager
def _contiguous_shard(
    head: nn.Module, tokens: Tensor, shard: ContextShard
) -> Generator[tuple[Tensor, ContextShard]]:
    """Run contiguous CP, restoring Miles' zigzag rows before the vocabulary projection."""
    assert shard.packed is not None
    group, width = shard.group, tokens.size(1)
    rank, size = group.rank(), group.size()
    lengths = shard.packed.physical_lengths
    ranks = torch.arange(size, device="cpu")
    zigzag = torch.cat((ranks, ranks.flip(0)))
    # owners[i, j] is the Miles rank holding contiguous shard i's token j.
    owners = torch.cat(
        [zigzag.repeat_interleave(n // (2 * size)) for n in lengths]
    ).view(size, width)
    send = tuple((owners == rank).sum(1).tolist())
    receive = tuple(torch.bincount(owners[rank], minlength=size).tolist())
    # Each Miles rank already holds its tokens in increasing global order.
    by_peer = owners[rank].argsort(stable=True).to(tokens.device)
    rows = _exchange(tokens[0].contiguous(), receive, send, group)
    ids = torch.empty_like(tokens).scatter_(1, by_peer[None], rows[None])

    packed = PackedDocuments.from_lengths(
        lengths, tokens.device, real_lengths=shard.packed.real_lengths
    )
    start = rank * width
    contiguous = replace(
        shard,
        packed=packed,
        start=start,
        position_ids=packed.position_ids[:, start : start + width],
        sequence_layout="contiguous",
    )

    def restore(_head: nn.Module, args: tuple[Tensor]) -> Tensor:
        hidden = args[0][0].index_select(0, by_peer)
        return _exchange(hidden, send, receive, group)[None]

    with head.register_forward_pre_hook(restore):
        yield ids, contiguous


def miles_forward(
    model: nn.Module,
    batch: dict,
    *,
    cp_group: dist.ProcessGroup | None = None,
) -> Tensor:
    """Return full logits in the token layout emitted by Miles get_batch.

    Each document starts at position zero. Packed THD preserves those boundaries.
    Miles' response layout owns target shifting, mask selection and loss scaling.
    """
    if batch.get("multimodal_train_inputs"):
        raise ValueError("Loom's Miles forward supports text inputs")

    tokens = batch["tokens"]
    lengths = batch["total_lengths"]
    if tokens.ndim != 2 or not lengths or min(lengths) <= 0:
        raise ValueError(
            "Expected Miles tokens [batch, sequence] and positive document lengths"
        )
    positions = batch.get("position_ids")
    if positions is not None and positions.shape != tokens.shape:
        raise ValueError("Loom expects one-dimensional text positions per sequence")
    tokens = tokens.to(next(model.parameters()).device)
    # Peer workspaces are shared by all layers. Every CP peer has the same
    # padded count. Only EP groups spanning data ranks need a collective max.
    base = (
        model.module
        if isinstance(model, nn.parallel.DistributedDataParallel)
        else model
    )
    if isinstance(base, (GptOss, Inkling2, Qwen3_5Moe)) and base.ep_backend == "peer":
        assert base.expert_parallel is not None
        group = base.expert_parallel.group
        count = tokens.numel()
        if cp_group is None or cp_group.size() % group.size():
            bound = tokens.new_tensor(count, dtype=torch.int64)
            dist.all_reduce(bound, op=dist.ReduceOp.MAX, group=group)
            count = int(bound.item())
        if count > base.peer_tokens_per_rank:
            base.reserve_peer_workspace(1 << (count - 1).bit_length())
    if cp_group is not None:
        shard = _context_shard(batch, tokens, cp_group)
        if isinstance(base, (Inkling2, Qwen3_5)):
            with _contiguous_shard(base.lm_head, tokens, shard) as (ids, contiguous):
                return model(ids, context_parallel=contiguous)
        return model(tokens, context_parallel=shard)

    slots = batch.get("adapter_slots")
    order = list(range(len(lengths)))
    restore: list[int] | None = None
    if slots is not None:
        # Miles supplies one adapter ID per document, including in THD layout.
        slots = torch.as_tensor(slots, device=tokens.device)
        if slots.shape != (len(lengths),) or slots.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Miles adapter_slots must contain one integer ID per document"
            )
        slot_ids = slots.tolist()
        order = sorted(order, key=slot_ids.__getitem__)
        if any(i != doc for i, doc in enumerate(order)):
            restore = [0] * len(order)
            for sorted_row, original_row in enumerate(order):
                restore[original_row] = sorted_row
            slots = slots[order]

    def forward(rows: Tensor) -> Tensor:
        if slots is None:
            return model(rows)
        return model(rows, adapter_slots=slots[:, None].expand_as(rows))

    width = tokens.size(1)
    boundaries = batch.get("cu_seqlens_host")
    if boundaries is None:
        if (
            len(lengths) != tokens.size(0)
            or max(lengths) > width
            or batch.get("max_seq_lens") != [width] * len(lengths)
        ):
            raise ValueError(
                "Expected complete CP=1 Miles BSHD rows or THD cu_seqlens_host"
            )
        if restore is None:
            return forward(tokens)
        return forward(tokens[order])[restore]

    ends = tuple(accumulate(lengths, initial=0))
    padding = width - ends[-1]
    expected = (*ends, width) if padding else ends
    if tokens.size(0) != 1 or padding < 0 or tuple(boundaries) != expected:
        raise ValueError(
            "Expected CP=1 Miles THD boundaries for whole documents and any tail padding"
        )
    if slots is None:
        if positions is None or batch.get("cu_seqlens") is None:
            raise ValueError("Packed Miles input requires position_ids and cu_seqlens")
        # Preserve Miles' alignment tail as a separate masked document.
        widths = (*lengths, padding) if padding else tuple(lengths)
        packed = PackedDocuments(
            widths, positions.to(tokens.device), batch["cu_seqlens"].to(tokens.device)
        )
        return model(tokens, packed=packed)

    # Group whole documents for the adapter kernels, then undo the permutation
    # before Miles selects response tokens. Never expand a pack to B x max_len.
    documents = tokens[0, : ends[-1]].split(lengths)
    widths = tuple(lengths[i] for i in order)
    rows = torch.cat([documents[i] for i in order]).unsqueeze(0)
    ids = torch.cat([slot.expand(n) for slot, n in zip(slots, widths, strict=True)])
    packed = PackedDocuments.from_lengths(widths, tokens.device)
    logits = model(rows, packed=packed, adapter_slots=ids.unsqueeze(0))
    pieces = logits[0].split(widths)
    result = [pieces[i] for i in restore] if restore is not None else list(pieces)
    if padding:
        result.append(logits.new_zeros((padding, logits.size(-1))))
    return torch.cat(result).unsqueeze(0)
