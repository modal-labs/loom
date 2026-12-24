from __future__ import annotations

from torch import nn

from loom.layers.linear import FP8BlockLinear, LoRALinear, SamplerProjection


def configure_sampler_projections(model: nn.Module, sampler_tp_size: int) -> None:
    for path, layer in model.named_modules():
        if not isinstance(layer, (FP8BlockLinear, LoRALinear)):
            continue
        name = path.rsplit(".", 1)[-1]
        if name in ("o_proj", "down_proj"):
            if layer.in_features % (sampler_tp_size * 128):
                raise ValueError(f"{path} needs 128 input columns per sampler TP tile")
            layer.sampler = SamplerProjection(
                sampler_tp_size, reduce=not path.endswith("shared_experts.down_proj")
            )
        elif name in (
            "q_a_proj",
            "kv_a_proj_with_mqa",
            "q_b_proj",
            "gate_proj",
            "up_proj",
        ):
            layer.sampler = SamplerProjection()
