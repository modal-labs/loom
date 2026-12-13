"""Frozen embedding tables read by CUDA directly from shared host memory."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from loom.host_memory import shared_pinned_like


class MXFP8Embedding(nn.Module):
    """Keep the checkpoint's E4M3 values and E8M0 per-row scale tensors."""

    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        if dim % 32:
            raise ValueError("MXFP8 embeddings require 32-column groups")
        self.weight = nn.Parameter(
            torch.empty(rows, dim, dtype=torch.float8_e4m3fn, device="meta"),
            requires_grad=False,
        )
        self.scale = nn.Parameter(
            torch.empty(rows, dim // 32, dtype=torch.float8_e8m0fnu, device="meta"),
            requires_grad=False,
        )

    def prepare_host(self, device: torch.device) -> None:
        """Allocate once per host before the writer streams checkpoint bytes."""
        for name, param in self.named_parameters():
            host = shared_pinned_like(param, device)
            setattr(self, name, nn.Parameter(host, requires_grad=False))

    def forward(self, indices: Tensor) -> Tensor:
        from loom.kernels.host_embedding import host_embedding

        return host_embedding(self.weight, indices, self.scale)
