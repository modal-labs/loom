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

    @classmethod
    def from_tokens(
        cls, input_ids: Tensor, features: Tensor, image_token_id: int
    ) -> ImageFeatures:
        """Bind frozen features to one document using ordinary text positions."""
        if input_ids.ndim != 1 or features.ndim != 2:
            raise ValueError("Expected token IDs [T] and image features [N, H]")
        indices = (input_ids == image_token_id).nonzero().flatten()
        if not len(indices) or len(indices) != len(features):
            raise ValueError("Image token count does not match the feature count")
        pos = torch.arange(len(input_ids), device=input_ids.device)
        return cls(features, indices, pos.expand(3, -1))


@dataclass(frozen=True, slots=True)
class ImageBatch:
    features: Tensor
    indices: Tensor  # flattened global offsets in original document order
    position_ids: Tensor  # [3, batch, sequence] before CP
    rank: int = 0
    columns: Tensor | None = None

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
        return ImageBatch(self.features, self.indices, self.position_ids, rank, columns)

    def rotary_positions(self) -> Tensor:
        if self.columns is None:
            return self.position_ids
        return self.position_ids.index_select(
            -1, self.columns.clamp_max(self.position_ids.size(-1) - 1)
        )

    def inject(self, hidden: Tensor, *, zigzag: bool = False) -> Tensor:
        """Insert before residual expansion, using the ownership at the embedding layer."""
        features, indices = self.features, self.indices
        if self.columns is not None:
            length = self.position_ids.size(-1)
            width = self.columns.numel()
            row, col = indices // length, indices % length
            if zigzag:
                # Each rank's document spans are ordered and disjoint.
                local = torch.searchsorted(self.columns, col).clamp_max(width - 1)
                owned = self.columns[local] == col
            else:
                local = col - self.rank * width
                owned = (local >= 0) & (local < width)
            keep = owned.nonzero().flatten()
            indices = (row * width + local).index_select(0, keep)
            features = features.index_select(0, keep)
        hidden.view(-1, hidden.size(-1)).index_copy_(
            0, indices, features.to(hidden.dtype)
        )
        return hidden
