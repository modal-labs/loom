"""Linear projections and LoRA adapters."""

from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..tracing import adapter_range


def _project(input, weight, bias, operand_dtype):
    if operand_dtype is None:
        return F.linear(input, weight, bias)
    if bias is not None:
        raise ValueError("Weight operand overrides require a bias-free projection")
    with torch.autocast(input.device.type, enabled=False):
        return F.linear(input.to(operand_dtype), weight.to(operand_dtype)).to(
            input.dtype
        )


class Linear(nn.Linear):
    """An nn.Linear with optional operand precision on a bias-free weight.

    The result stays in the input dtype when an override is active. Storage and
    accumulated gradients keep the dtype of the original weight parameter.
    """

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        self.compute_dtypes: dict[str, torch.dtype] = {}

    def forward(self, input: Tensor) -> Tensor:
        return _project(
            input, self.weight, self.bias, self.compute_dtypes.get("weight")
        )


class LoRALinear(nn.Module):
    """A linear projection plus a unit-scaled FP32 adapter. attach_lora freezes the base."""

    def __init__(self, base: nn.Linear, rank: int, *, projection: str = "linear"):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        if (
            type(base) not in (nn.Linear, Linear)
            or "forward" in vars(base)
            or any(
                (
                    base._forward_hooks,
                    base._forward_pre_hooks,
                    base._backward_hooks,
                    base._backward_pre_hooks,
                )
            )
        ):
            raise ValueError(
                "LoRA requires a plain nn.Linear or Loom Linear without custom forward or hooks"
            )
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.register_parameter("bias", base.bias)
        self.lora_alpha = rank
        self.projection = projection
        self.compute_dtypes = (
            base.compute_dtypes.copy() if isinstance(base, Linear) else {}
        )
        options = {"bias": False, "dtype": torch.float32, "device": base.weight.device}
        self.lora_A = nn.Linear(base.in_features, rank, **options)
        self.lora_B = nn.Linear(rank, base.out_features, **options)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: Tensor) -> Tensor:
        overrides = self.compute_dtypes
        adapt_precision = "lora_A" in overrides or "lora_B" in overrides
        # Explicit arithmetic wins over an enclosing AMP scope. Leave the base
        # projection and the default adapter path in the caller's AMP context.
        with (
            torch.autocast(x.device.type, enabled=False)
            if adapt_precision
            else nullcontext()
        ):
            a_dtype = overrides.get("lora_A", x.dtype)
            b_dtype = overrides.get("lora_B", x.dtype)
            with adapter_range(f"{self.projection}.A"):
                reduced = F.linear(x.to(a_dtype), self.lora_A.weight.to(a_dtype))
            with adapter_range(f"{self.projection}.B"):
                if adapt_precision:
                    reduced = reduced.to(b_dtype)
                update = F.linear(reduced, self.lora_B.weight.to(b_dtype))
                if adapt_precision:
                    update = update.to(x.dtype)
        return _project(x, self.weight, self.bias, overrides.get("weight")) + update


def attach_lora(model: nn.Module, rank: int) -> None:
    """Freeze the model and attach trainable adapters to its named linear targets."""
    targets = getattr(model, "lora_targets", ())
    if not targets:
        raise ValueError("Set lora_targets on the model to use a positive LoRA rank")
    layers = {
        path: module
        for path, module in model.named_modules()
        if path and path.rsplit(".", 1)[-1] in targets
    }
    missing = set(targets) - {path.rsplit(".", 1)[-1] for path in layers}
    if missing:
        raise ValueError(f"LoRA targets did not match linear layers: {sorted(missing)}")
    replacements = {
        path: LoRALinear(base, rank, projection=path.rsplit(".", 1)[-1])
        for path, base in layers.items()
    }
    model.requires_grad_(False)
    for path, adapter in replacements.items():
        model.set_submodule(path, adapter)
