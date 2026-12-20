"""Select trainable decoder projections without changing checkpoint ownership."""

from __future__ import annotations

import torch
from torch import nn

from ..hardware import training_gpu_family
from ..kernels.rounding import model_rounding_key
from ..layers.linear import Linear, MXFP8Linear
from .base import Model


def configure_mxfp8_training(model: nn.Module, *, enabled: bool) -> None:
    """Bind stable projection names before EP and FSDP setup."""
    layers = getattr(model, "decoder_layers", None)
    if not isinstance(model, Model) or layers is None:
        raise ValueError("MXFP8 training requires a Loom decoder")
    banks = getattr(model, "expert_banks", lambda: ())()
    key = None
    if enabled:
        excluded = model.full_finetuning_exclusions()
        if any(not p.requires_grad and p not in excluded for p in model.parameters()):
            raise ValueError(
                "MXFP8 training requires a fully trainable decoder without LoRA"
            )
        head = model.lm_head
        if not isinstance(head, nn.Linear) or head.weight.dtype != torch.bfloat16:
            raise ValueError("MXFP8 training requires BF16 model weights")
        device = head.weight.device
        if training_gpu_family(device) != "blackwell":
            raise ValueError("MXFP8 training requires Blackwell")
        key = model_rounding_key(model)
        # Narrow projections spend more time casting than they save on GEMMs.
        minimum = min(head.in_features, 2048)

    for i, bank in enumerate(banks):
        bank.training_grad_key = key.site(f"experts.{i}") if key else None
    converted = False
    for i, layer in enumerate(layers()):
        for prefix, parent in layer.named_modules():
            for name, child in parent.named_children():
                site = f"linear.{i}.{prefix}.{name}"
                if isinstance(child, MXFP8Linear):
                    child.training_grad_key = key.site(site) if key else None
                    converted = True
                elif (
                    key is not None
                    and type(child) in (nn.Linear, Linear)
                    and child.weight.requires_grad
                    and min(child.weight.shape) >= minimum
                    and all(d % 32 == 0 for d in child.weight.shape)
                ):
                    setattr(parent, name, MXFP8Linear(child, key.site(site)))
                    converted = True
    if enabled and not converted and not banks:
        raise ValueError("No projections support MXFP8 training in this decoder")
    model.mxfp8_training = enabled
