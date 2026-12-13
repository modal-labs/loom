"""Text-only, CP=1 forward callback for Miles' torch-native StepRunner."""

from __future__ import annotations

from itertools import accumulate

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from loom.engine import PackedDocuments


def miles_forward(model: nn.Module, batch: dict) -> Tensor:
    """Return full logits in the token layout emitted by Miles get_batch.

    Each document starts at position zero. FA4 consumes packed THD
    directly. Other backends pad independent documents and restore the rows.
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
    base = (
        model.module
        if isinstance(model, nn.parallel.DistributedDataParallel)
        else model
    )
    if slots is None and base.backbone.config._attn_implementation == "loom_fa4":
        # Miles already reset positions and built device offsets, including
        # the optional final segment of fully masked alignment padding.
        widths = (*lengths, padding) if padding else tuple(lengths)
        packed = PackedDocuments(widths, batch["position_ids"], batch["cu_seqlens"])
        return model(tokens, packed=packed)
    documents = tokens[0, : ends[-1]].split(lengths)
    logits = forward(pad_sequence([documents[i] for i in order], batch_first=True))
    # Alignment padding is outside every response. Leave zero logits in those rows.
    rows = [
        logits[restore[i] if restore is not None else i, :length]
        for i, length in enumerate(lengths)
    ]
    if padding:
        rows.append(logits.new_zeros((padding, logits.size(-1))))
    return torch.cat(rows).unsqueeze(0)
