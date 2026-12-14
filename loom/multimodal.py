"""Frozen image embeddings in document order and their context-parallel layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .engine import PackedDocuments


@dataclass(frozen=True, slots=True)
class ImageFeatures:
    """One document's merged image rows, placeholder offsets and M-RoPE positions."""

    features: Tensor  # [patches, hidden], in document order
    indices: Tensor  # [patches], relative to the start of this document
    position_ids: Tensor  # [3, real_tokens]


@dataclass(frozen=True, slots=True)
class ImageBatch:
    features: Tensor
    indices: Tensor  # flattened indices in the decoder's embedding stream
    position_ids: Tensor  # [3, batch, sequence] in the attention stream

    @classmethod
    def pack(
        cls,
        docs: tuple[ImageFeatures | None, ...],
        ids: Tensor,
        packed: PackedDocuments | None,
    ) -> ImageBatch:
        widths = packed.physical_lengths if packed else (ids.size(1),) * len(ids)
        real = packed.real_lengths if packed else widths
        positions, indices, features = [], [], []
        offset = 0
        for doc, width, n in zip(docs, widths, real, strict=True):
            if doc is None:
                pos = (
                    packed.position_ids[0, offset : offset + width]
                    if packed
                    else torch.arange(width, device=ids.device)
                )
                positions.append(pos.expand(3, -1))
            else:
                x, i, pos = doc.features, doc.indices, doc.position_ids
                if (
                    x.ndim != 2
                    or not x.numel()
                    or x.requires_grad
                    or not x.is_floating_point()
                    or i.shape != (len(x),)
                    or i.dtype != torch.long
                    or pos.shape != (3, n)
                    or pos.dtype != torch.long
                    or not (x.device == i.device == pos.device == ids.device)
                    or (features and x.size(1) != features[0].size(1))
                ):
                    raise ValueError(
                        "Invalid frozen image features, offsets or position IDs"
                    )
                # Bounds are document-local, even if a larger offset would
                # still be a valid index in the next tenant's document.
                if not ((i[0] >= 0) & (i[-1] < n) & (i[1:] > i[:-1]).all()):
                    raise ValueError("Image offsets must increase within one document")
                features.append(x)
                indices.append(i + offset)
                positions.append(F.pad(pos, (0, width - n)))
            offset += width
        return cls(
            torch.cat(features),
            torch.cat(indices),
            torch.cat(positions, 1).view(3, *ids.shape),
        )

    def invalid_for(self, model: nn.Module, ids: Tensor) -> Tensor | bool:
        token = getattr(model, "image_token_id", None)
        if token is None or self.features.size(1) != getattr(
            model, "image_feature_width", None
        ):
            return True
        placeholders = ids.reshape(-1) == token
        return (
            (placeholders.sum() != self.indices.numel())
            | ~placeholders.index_select(0, self.indices).all()
            | ~torch.isfinite(self.features).all()
        )

    def shard(self, rank: int, columns: Tensor) -> ImageBatch:
        """Recurrent layers embed contiguous chunks. Attention uses per-document zigzag."""
        width = columns.numel()
        length = self.position_ids.size(-1)
        row = self.indices // length
        col = self.indices % length - rank * width
        keep = ((col >= 0) & (col < width)).nonzero().flatten()
        return ImageBatch(
            self.features.index_select(0, keep),
            (row * width + col).index_select(0, keep),
            self.position_ids.index_select(-1, columns),
        )
