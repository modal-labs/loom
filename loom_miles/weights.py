"""Stream Loom parameters to Miles rollout engines."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, cast

import torch
import torch.distributed as dist
from miles.backends.training_utils.parallel import get_parallel_state
from miles.backends.training_utils.weight_update.hf_weight_iterator import (
    HfWeightIteratorBase,
)
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.utils.lora.utils import AdapterSpec, build_lora_config, lora_rollout_enabled
from torch import Tensor
from torch.distributed.tensor import DTensor

from loom.checkpoint import _slot_weights
from loom.layers import LoRALinear
from loom.layers.expert_lora import ExpertLoRA

from .lora import adapter_name


class _LoomWeightUpdater(WeightUpdater):
    def _get_updated_adapters(self) -> list[tuple[str, object]]:
        # File-based PEFT exports keep the original alpha in adapter_config.json.
        if not self.is_lora or not self.protocol.use_weight_update_session:
            return super()._get_updated_adapters()
        # Publish the exact BF16 factors used by Loom. The live B already
        # includes the scale, so SGLang must register these with alpha = rank.
        model = self._hf_weight_iterator.model
        return [
            (adapter_name(slot), AdapterSpec(slot, config.rank, config.rank))
            for slot, config in enumerate(model.lora_adapters)
        ]


def build_weight_updater(args: Any, model: Any, hf_config: Any) -> WeightUpdater:
    """Keep Miles' transfer protocol and registration lifecycle for all slots."""
    is_lora = lora_rollout_enabled(args)
    return _LoomWeightUpdater(
        args,
        model,
        weights_getter=lambda: None,
        model_name=args.model_name or type(hf_config).__name__.lower(),
        quantization_config=getattr(hf_config, "quantization_config", None),
        iterator_factory=LoomWeightIterator.build,
        parallel_state=get_parallel_state(),
        is_lora=is_lora,
        lora_sync_config=build_lora_config(
            args, target_modules=args.lora_adapter_targets
        )
        if is_lora
        else None,
    )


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
        if adapter is None and self.model.num_adapters == 1:
            slot = 0
            scale = self.model.lora_adapters[slot].scale
        elif (
            isinstance(adapter, AdapterSpec)
            and 0 <= adapter.slot < self.model.num_adapters
        ):
            slot = adapter.slot
            if adapter.rank != self.model.lora_adapters[slot].rank:
                raise ValueError("Rollout rank must match the selected LoRA slot")
            scale = adapter.alpha / adapter.rank
        else:
            raise ValueError("Expected a valid LoRA adapter slot for publication")
        layers = {
            n: m for n, m in self.model.named_modules() if isinstance(m, LoRALinear)
        }
        experts = {
            n: m
            for n, m in self.model.named_modules()
            if n.endswith(".expert_lora") and isinstance(m, ExpertLoRA)
        }
        if experts:
            # Miles moves server flags into the resolved SGLang config. Actor
            # groups can override the default independently of frozen models.
            sglang = getattr(self.args, "sglang", None)
            shared = (
                sglang.actor_value("experts_shared_outer_loras")
                if sglang is not None
                and "experts_shared_outer_loras" in sglang.base_args
                else getattr(self.args, "sglang_experts_shared_outer_loras", None)
            )
            if shared is not None and any(
                m.shared_outer != shared for m in experts.values()
            ):
                raise ValueError("Loom and SGLang must use the same expert LoRA layout")
        # Miles adds the adapter name to bare HF keys. SGLang stacks the
        # separate gate/up branches and expects one expert on shared factors.
        tensors = _slot_weights(layers, experts, slot)
        for name, value in tensors.items():
            if ".experts." in name and value.ndim == 2:
                tensors[name] = value.unsqueeze(0)
        for unit in self._units(tensors, materialize=materialize, scale=scale):
            ((name, value),) = unit
            if ".linear_attn.in_proj_qkv." not in name:
                yield unit
                continue
            # Miles serves GDN's three projections separately. Loom's packed
            # update has a shared input factor and consecutive Q/K/V output rows.
            config = self.model.backbone.config
            qk = config.linear_num_key_heads * config.linear_key_head_dim
            v = config.linear_num_value_heads * config.linear_value_head_dim
            pieces = (
                (value, value.clone(), value.clone())
                if name.endswith(".lora_A.weight")
                else value.split((qk, qk, v))
            )
            yield [
                (name.replace("in_proj_qkv", f"in_proj_{part}"), piece)
                for part, piece in zip("qkv", pieces, strict=True)
            ]
