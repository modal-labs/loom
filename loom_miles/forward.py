"""Convert Miles text batches into complete Loom microbatches."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F

from loom.engine import Microbatch, PackedDocuments, _forward_batch
from loom.kernels.attention.cp.layout import aligned_document_lengths
from loom.train import Trainer


def miles_microbatch(
    model: nn.Module,
    batch: dict,
    *,
    cp: int = 1,
    sr_seed: int | None = None,
) -> Microbatch:
    """Loom slices complete documents. Miles retains the local loss metadata."""
    if batch.get("multimodal_train_inputs"):
        raise ValueError("Loom's Miles forward supports text inputs")

    tokens = batch["tokens"]
    lengths = tuple(batch["total_lengths"])
    if tokens.ndim != 2 or not lengths or min(lengths) <= 0:
        raise ValueError(
            "Expected Miles tokens [batch, sequence] and positive document lengths"
        )
    positions = batch.get("position_ids")
    if positions is not None and positions.shape != tokens.shape:
        raise ValueError("Loom expects one-dimensional text positions per sequence")
    device = next(model.parameters()).device
    # Miles sends the same batch to the policy and the unadapted reference.
    adapters = getattr(model, "num_adapters", 0)
    slots = batch.get("adapter_slots") if adapters else None
    if adapters > 1 and slots is None:
        raise ValueError("Multi-LoRA Miles batches require adapter_slots")
    ids: tuple[int, ...] = ()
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
        if cp > 1 and ids != tuple(sorted(ids)):
            raise ValueError("Miles zigzag CP requires sorted adapter_slots")

    packed = None
    width = tokens.size(1)
    boundaries = batch.get("cu_seqlens_host")
    if boundaries is None:
        if (
            cp != 1
            or len(lengths) != tokens.size(0)
            or max(lengths) > width
            or batch.get("max_seq_lens") != [width] * len(lengths)
        ):
            raise ValueError(
                "Expected complete CP=1 Miles BSHD rows or THD cu_seqlens_host"
            )
    else:
        # The local loss expects one slice of each document, followed by an
        # optional masked tail. Loom handles per-document padding and zigzag.
        aligned = aligned_document_lengths(lengths, 2 * cp) if cp > 1 else lengths
        padding = width * cp - sum(aligned)
        expected = tuple(accumulate(aligned, initial=0))
        if padding:
            expected += (width * cp,)
        if (
            tokens.size(0) != 1
            or padding < 0
            or (cp > 1 and padding % (2 * cp))
            or tuple(boundaries) != expected
        ):
            raise ValueError(
                f"Expected CP={cp} Miles THD boundaries for whole documents and any tail padding"
            )
        if cp > 1:
            docs = batch["unconcat_tokens"]
            if tuple(t.numel() for t in docs) != lengths:
                raise ValueError("Expected complete Miles documents in unconcat_tokens")
            tokens = torch.cat(docs)[None]
            if padding:
                tokens = F.pad(tokens, (0, padding))
            positions = None

        widths = (*lengths, padding) if padding else lengths
        if positions is None:
            positions = torch.cat([torch.arange(n, device="cpu") for n in widths])[None]
        packed = PackedDocuments(
            widths,
            positions.to(device, non_blocking=True),
            real_lengths=(*lengths, 0) if padding else lengths,
        )

    if (
        slots is not None
        and packed is not None
        and len(packed.physical_lengths) > len(ids)
    ):
        # The masked alignment tail belongs to the last adapter.
        slots = torch.cat((slots, slots[-1:]))

    # Slot activity depends on supervised responses. Under CP the input mask
    # is already sharded, so rebuild it from the complete responses before
    # Loom shifts the targets and assigns each prediction to its rank.
    mask = batch.get("input_loss_masks") if cp == 1 else None
    if mask is None and (responses := batch.get("loss_masks")) is not None:
        mask = torch.cat(
            [
                F.pad(m, (n - m.numel(), 0 if packed else width - n))
                for m, n in zip(responses, lengths, strict=True)
            ]
        )
        mask = F.pad(mask, (0, tokens.numel() - mask.numel())).view_as(tokens)
    if mask is not None:
        mask = mask.to(device=device, dtype=torch.bool)
    elif packed is None and min(lengths) < width:
        mask = (
            torch.arange(width, device=device)
            < torch.tensor(lengths, device=device)[:, None]
        )
    return Microbatch(
        tokens.to(device),
        loss_mask=mask,
        packed=packed,
        adapter_slots=slots,
        sr_seed=sr_seed,
    )


@contextmanager
def miles_logits(
    trainer: Trainer, inputs: Microbatch, *, backward: bool = True
) -> Generator[torch.Tensor]:
    """Miles scores only the local response tokens and runs backward here."""
    with trainer._execution(inputs, backward=backward) as batch:
        logits = _forward_batch(trainer.model, batch, 0)
        if inputs._slots != tuple(sorted(inputs._slots)):
            # Unsorted documents only occur without CP, with any padding last.
            rows = batch["row_indices"].flatten()
            order = rows.masked_fill(rows < 0, len(rows)).argsort(stable=True)
            logits = logits.flatten(0, 1).index_select(0, order).view_as(logits)
        if inputs.packed is None:
            # BSHD callers expect their original independent rows back.
            logits = logits.reshape(*inputs.input_ids.shape, -1)
        yield logits


def miles_forward(trainer: Trainer, batch: dict, *, cp: int) -> torch.Tensor:
    inputs = miles_microbatch(trainer.model, batch, cp=cp)
    with miles_logits(trainer, inputs, backward=False) as logits:
        return logits
