"""Local gradient accumulation for full fine-tuning."""

from __future__ import annotations

import torch
from torch import nn


def full_fine_tuning(model: nn.Module) -> bool:
    """Custom modules can contain LoRA factors without declaring slots at the root."""
    return not any(getattr(m, "num_adapters", 0) for m in model.modules())


def configure_gradient_accumulation(model: nn.Module) -> None:
    """Set the leaf gradient dtype before FSDP creates its parameter shards."""
    for p in model.parameters():
        if p.requires_grad and p.dtype in (torch.bfloat16, torch.float16):
            p.grad_dtype = torch.float32
