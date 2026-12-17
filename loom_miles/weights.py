"""Stream Loom parameters to Miles rollout engines."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import torch
import torch.distributed as dist
from miles.backends.training_utils.weight_update.hf_weight_iterator import (
    HfWeightIteratorBase,
)
from torch import Tensor
from torch.distributed.tensor import DTensor

from loom.checkpoint import _gdn_widths, _sglang_factor, _slot_weights
from loom.layers import LoRALinear
from loom.layers.expert_lora import ExpertLoRA


class LoomWeightIterator(HfWeightIteratorBase):
    def _units(
        self, tensors: Mapping[str, Tensor], *, materialize: bool, scale: float = 1.0
    ) -> Iterator[list[tuple[str, Tensor]]]:
        ep = getattr(self.model, "expert_parallel", None)
        shards = set(self.model.expert_sharded_parameters()) if ep else set()
        for name, parameter in tensors.items():
            # Reassemble each owner's FSDP shards before concatenating the
            # expert intervals in checkpoint order. Non-senders join both.
            value = parameter.detach()
            if scale != 1 and name.endswith(".lora_B.weight"):
                # SGLang applies alpha / rank itself, so send PEFT's B.
                value = value / scale
            if isinstance(value, DTensor):
                value = cast(DTensor, value.bfloat16()).full_tensor()
            if ep and parameter in shards:
                local = value.bfloat16().contiguous()
                value = local.new_empty(
                    (ep.group.size() * local.size(0), *local.shape[1:])
                )
                dist.all_gather_single(value, local, group=ep.group)
            elif materialize and not isinstance(parameter, DTensor):
                value = value.to(torch.bfloat16, copy=True)
            if materialize:
                yield [(name, value.contiguous())]

    def _iter_hf_param_units(
        self, weights: Mapping[str, Tensor] | None, *, materialize: bool
    ) -> Iterator[list[tuple[str, Tensor]]]:
        if weights is not None:
            raise ValueError("Loom streams the live model")
        if self.model.num_adapters or self.quantization_config:
            raise ValueError(
                "Full weight updates require an unquantized model without LoRA"
            )
        yield from self._units(
            dict(self.model.named_parameters()), materialize=materialize
        )

    def _iter_hf_adapter_units(
        self, adapter: object | None, *, materialize: bool
    ) -> Iterator[list[tuple[str, Tensor]]]:
        if adapter is not None or self.model.num_adapters != 1:
            raise ValueError("Loom rollout publication requires a single LoRA adapter")
        layers = {
            n: m for n, m in self.model.named_modules() if isinstance(m, LoRALinear)
        }
        experts = {
            n: m for n, m in self.model.named_modules() if isinstance(m, ExpertLoRA)
        }
        if experts and not getattr(
            self.args, "sglang_experts_shared_outer_loras", True
        ):
            raise ValueError("SGLang must enable shared outer expert LoRAs")
        tensors = _slot_weights(layers, experts, 0)
        widths = _gdn_widths(self.model)
        config = self.model.lora_adapters[0]
        scale = config.scale if config else 1.0
        for unit in self._units(tensors, materialize=materialize, scale=scale):
            ((name, value),) = unit
            yield _sglang_factor(name, value, widths)
