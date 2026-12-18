"""Text-only forward callback for Miles' torch-native StepRunner."""

from __future__ import annotations

from itertools import accumulate

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.engine import PackedDocuments
from loom.kernels.attention.cp.layout import aligned_document_lengths
from loom.layers.adapter_routing import AdapterRouting
from loom.models.gpt_oss import GptOss
from loom.models.inkling2 import Inkling2
from loom.models.moe import RoutedModel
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
    ):
        raise ValueError("Loom CP requires zigzag THD with positions")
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
    packed = PackedDocuments.from_lengths(widths, tokens.device, real_lengths=lengths)
    return ContextShard(
        group=group,
        position_ids=positions,
        packed=packed,
        start=group.rank() * (widths[0] // block),
        global_length=total,
        sequence_lengths=(tokens.size(1),) * size,
    )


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
    if (
        isinstance(model, (GptOss, Inkling2, RoutedModel))
        and model.expert_parallel is not None
    ):
        group = model.expert_parallel.group
        count = tokens.numel()
        if cp_group is None or cp_group.size() % group.size():
            bound = tokens.new_tensor(count, dtype=torch.int64)
            dist.all_reduce(bound, op=dist.ReduceOp.MAX, group=group)
            count = int(bound.item())
        if count > model.peer_tokens_per_rank:
            model.reserve_peer_workspace(1 << (count - 1).bit_length())

    # Miles sends the same batch to the policy and the unadapted reference.
    adapters = getattr(model, "num_adapters", 0)
    slots = batch.get("adapter_slots") if adapters else None
    if adapters > 1 and slots is None:
        raise ValueError("Multi-LoRA Miles batches require adapter_slots")
    ids: tuple[int, ...] = ()
    order = list(range(len(lengths)))
    restore: list[int] | None = None
    if slots is not None:
        # Miles supplies one host adapter ID per document, including in THD layout.
        slots = torch.as_tensor(slots, device="cpu")
        if slots.shape != (len(lengths),) or slots.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Miles adapter_slots must contain one integer ID per document"
            )
        ids = tuple(slots.tolist())
        if min(ids) < 0 or max(ids) >= adapters:
            raise ValueError(f"Miles adapter_slots must be in [0, {adapters})")
        order = sorted(order, key=ids.__getitem__)
        if any(i != doc for i, doc in enumerate(order)):
            if cp_group is not None:
                raise ValueError("Miles zigzag CP requires sorted adapter_slots")
            restore = [0] * len(order)
            for sorted_row, original_row in enumerate(order):
                restore[original_row] = sorted_row
            ids = tuple(ids[i] for i in order)

    def routing(widths: tuple[int, ...]) -> AdapterRouting:
        # The masked alignment tail belongs to the last adapter in Miles.
        owners = (*ids, ids[-1]) if len(widths) > len(ids) else ids
        rows = torch.repeat_interleave(
            tokens.new_tensor(owners),
            tokens.new_tensor(widths),
            output_size=sum(widths),
        )
        return AdapterRouting.from_documents(rows, widths, owners)

    if cp_group is not None:
        shard = _context_shard(batch, tokens, cp_group)
        if not ids:
            return model(tokens, context_parallel=shard)
        assert shard.packed is not None
        widths = tuple(n // cp_group.size() for n in shard.packed.physical_lengths)
        return model(tokens, context_parallel=shard, adapter_slots=routing(widths))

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
        if not ids:
            return model(tokens)
        rows = tokens[order] if restore is not None else tokens
        logits = model(rows, adapter_slots=routing((width,) * len(lengths)))
        return logits[restore] if restore is not None else logits

    ends = tuple(accumulate(lengths, initial=0))
    padding = width - ends[-1]
    expected = (*ends, width) if padding else ends
    if tokens.size(0) != 1 or padding < 0 or tuple(boundaries) != expected:
        raise ValueError(
            "Expected CP=1 Miles THD boundaries for whole documents and any tail padding"
        )
    # Miles already sorts documents. Only direct callers with unsorted slots
    # need a permutation and its inverse. Leave the masked tail at the end.
    widths = (*lengths, padding) if padding else tuple(lengths)
    if positions is None:
        if not ids:
            raise ValueError("Packed Miles input requires position_ids")
        starts = torch.repeat_interleave(
            tokens.new_tensor(expected[:-1]),
            tokens.new_tensor(widths),
            output_size=width,
        )
        positions = (torch.arange(width, device=tokens.device) - starts)[None]
    else:
        positions = positions.to(tokens.device)
    if restore is not None:
        if padding:
            order.append(len(lengths))
            restore.append(len(lengths))
        columns = torch.arange(width, device=tokens.device).split(widths)
        permutation = torch.cat([columns[i] for i in order])
        tokens = tokens.index_select(1, permutation)
        positions = positions.index_select(1, permutation)
        widths = tuple(widths[i] for i in order)
    packed = PackedDocuments(widths, positions)
    if not ids:
        return model(tokens, packed=packed)
    logits = model(tokens, packed=packed, adapter_slots=routing(widths))
    if restore is None:
        return logits
    pieces = logits.split(widths, dim=1)
    return torch.cat([pieces[i] for i in restore], dim=1)
