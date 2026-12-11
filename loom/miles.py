"""Text-only, CP=1 forward callback for Miles' torch-native StepRunner."""

from itertools import accumulate

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence


def miles_forward(model: nn.Module, batch: dict) -> Tensor:
    """Return full logits in the token layout emitted by Miles get_batch.

    Each document starts at position zero. For packed THD, run one padded
    model forward across independent documents, then restore the packed rows.
    Miles' response layout owns target shifting, mask selection and loss scaling.
    """
    if batch.get("multimodal_train_inputs") or batch.get("adapter_slots") is not None:
        raise ValueError("Loom's Miles forward supports text with a single adapter")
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
        return model(tokens)

    ends = tuple(accumulate(lengths, initial=0))
    padding = width - ends[-1]
    expected = (*ends, width) if padding else ends
    if tokens.size(0) != 1 or padding < 0 or tuple(boundaries) != expected:
        raise ValueError(
            "Expected CP=1 Miles THD boundaries for whole documents and any tail padding"
        )
    documents = tokens[0, : ends[-1]].split(lengths)
    logits = model(pad_sequence(documents, batch_first=True))
    # Alignment padding is outside every response. Leave zero logits in those rows.
    rows = [logits[i, :length] for i, length in enumerate(lengths)]
    if padding:
        rows.append(logits.new_zeros((padding, logits.size(-1))))
    return torch.cat(rows).unsqueeze(0)
