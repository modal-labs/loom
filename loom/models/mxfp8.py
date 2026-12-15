"""Select trainable decoder projections without changing checkpoint ownership."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from ..hardware import training_gpu_family
from ..kernels.rounding_rng import SeedGenerator
from ..layers.linear import Linear, MXFP8Linear
from .base import Model


def configure_mxfp8_training(model: nn.Module, *, enabled: bool, experts: str) -> None:
    """Bind one checkpointed Philox cursor per rank before EP and FSDP setup."""
    layers = getattr(model, "decoder_layers", None)
    if not isinstance(model, Model) or layers is None:
        raise ValueError("MXFP8 training requires a Loom decoder")
    banks = getattr(model, "expert_banks", lambda: ())()
    rng = None
    if enabled:
        if any(not p.requires_grad for p in model.parameters()):
            raise ValueError(
                "MXFP8 training requires a fully trainable decoder without LoRA"
            )
        if banks and experts not in ("auto", "cute"):
            raise ValueError("MXFP8 training requires auto or cute experts")
        head = model.lm_head
        if not isinstance(head, nn.Linear) or head.weight.dtype != torch.bfloat16:
            raise ValueError("MXFP8 training requires BF16 model weights")
        device = head.weight.device
        if training_gpu_family(device) != "blackwell":
            raise ValueError("MXFP8 training requires Blackwell")
        rank = dist.get_rank() if dist.is_initialized() else 0
        rng = model.rounding_rng or SeedGenerator(torch.initial_seed() ^ rank, device)
        # Narrow projections spend more time casting than they save on GEMMs.
        minimum = min(head.in_features, 2048)

    for bank in banks:
        bank.training_grad_rng = rng
    converted = False
    for layer in layers():
        for parent in layer.modules():
            for name, child in parent.named_children():
                if isinstance(child, MXFP8Linear):
                    child.training_grad_rng = rng
                    converted = True
                elif (
                    rng is not None
                    and type(child) in (nn.Linear, Linear)
                    and min(child.weight.shape) >= minimum
                    and all(d % 32 == 0 for d in child.weight.shape)
                ):
                    setattr(parent, name, MXFP8Linear(child, rng))
                    converted = True
    if enabled and not converted and not banks:
        raise ValueError("No projections support MXFP8 training in this decoder")
    model.rounding_rng = rng
    model.mxfp8_training = enabled
