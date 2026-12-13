"""Chunk-local projection for a frozen output head with trainable LoRA factors."""

from __future__ import annotations

import torch
from torch import Tensor

from ..kernels.head import CombinedLogprobs
from .linear import LoRALinear


class CombinedHead:
    """Share one packed [W, B] across consecutive chunks of the same adapter."""

    def __init__(self, head: torch.nn.Module, states: Tensor) -> None:
        if (
            not isinstance(head, LoRALinear)
            or head.bias is not None
            or head.weight.requires_grad
            or not states.is_cuda
            or states.dtype != torch.bfloat16
            or head.weight.dtype != torch.bfloat16
            or torch.is_autocast_enabled("cuda")
            or any(
                dtype != torch.bfloat16
                for i in range(head.num_adapters)
                for dtype in head.adapter_for_slot(i).compute_dtypes.values()
            )
        ):
            raise ValueError(
                "combined head requires a bias-free frozen CUDA BF16 LoRA projection with BF16 operands"
            )
        self.head = head
        self.slot: int | None = None
        self.packed: Tensor

    def __call__(self, rows: Tensor, labels: Tensor, slot: int) -> Tensor:
        factors = self.head.adapter_for_slot(slot)
        a, b = factors.lora_A.weight, factors.lora_B.weight
        if slot != self.slot:
            # This cache belongs to one invocation of chunked_target_logprobs.
            # Do not retain a copy on the module across optimizer steps.
            weight = self.head.weight
            self.packed = (
                torch.cat((weight, b.detach().bfloat16()), dim=1)
                if b.size(1)
                else weight
            )
            self.slot = slot
        z = rows @ a.bfloat16().T if a.size(0) else rows[:, :0]
        return CombinedLogprobs.apply(rows, z, self.packed, b, labels.contiguous())
