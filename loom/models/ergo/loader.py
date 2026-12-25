"""Stream Amazon Ergo's fused QKV and expert-major MXFP4 checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor

from ..snapshot import WeightIndex, validate_weight
from .model import Ergo, MoE


@torch.no_grad()
def load_weights(model: Ergo, directory: Path, device: torch.device) -> None:
    index = WeightIndex(directory)
    model.to_empty(device=device)
    targets: dict[str, Tensor | tuple[Tensor, ...]] = {
        "tok_embeddings.weight": model.backbone.embed_tokens.weight,
        "norm.weight": model.backbone.norm.weight,
        "output.weight": model.lm_head.weight,
    }
    shards = {}
    for i, layer in enumerate(model.decoder_layers()):
        prefix = f"layers.{i}."
        for name, param in layer.named_parameters():
            if not name.startswith(("self_attn.", "mlp.")):
                targets[prefix + name] = param
        attn = layer.self_attn
        targets[prefix + "attention.wqkv.weight"] = (
            attn.q_proj.weight,
            attn.k_proj.weight,
            attn.v_proj.weight,
        )
        targets[prefix + "attention.wo.weight"] = attn.o_proj.weight
        targets[prefix + "attention.q_norm.weight"] = attn.q_norm.weight
        targets[prefix + "attention.k_norm.weight"] = attn.k_norm.weight

        prefix += "feed_forward."
        mlp = layer.mlp
        if not isinstance(mlp, MoE):
            targets[prefix + "up.weight"] = mlp.up_proj.weight
            targets[prefix + "down.weight"] = mlp.down_proj.weight
            continue
        # The shared projections and the router are stored input-major.
        shared = mlp.shared_experts
        assert shared.norm is not None
        targets[prefix + "shared_up_proj"] = shared.up_proj.weight.T
        targets[prefix + "shared_down_proj"] = shared.down_proj.weight.T
        targets[prefix + "shared_expert_output_norm.scale"] = shared.norm.weight
        targets[prefix + "gate_kernel"] = mlp.gate.weight.T
        targets[prefix + "router_bias"] = mlp.gate.e_score_correction_bias
        bank = mlp.experts
        assert bank.output_norm is not None
        packed: dict[str, Tensor] = {
            prefix + "expert_output_norm.scale": bank.output_norm
        }
        for name, weight in (
            ("up_proj", bank.gate_up_proj),
            ("down_proj", bank.down_proj),
        ):
            assert isinstance(weight, BlockScaledTensor)
            packed[prefix + name] = weight.blocks.flatten(-2)
            packed[prefix + name + "_scale"] = weight.scales
        targets.update(packed)
        shards.update(dict.fromkeys(packed, bank))

    for reader, keys in index.shards(targets):
        for key in keys:
            if key in shards:
                bank = shards[key]
                stored = reader.get_slice(key)
                if stored.get_shape()[0] != bank.total_experts:
                    raise ValueError(f"Unexpected expert count for {key}")
                value = stored[slice(*bank.expert_range)]
            else:
                value = reader.get_tensor(key)
            target = targets[key]
            if isinstance(target, tuple):
                parts = value.split([p.size(0) for p in target])
            else:
                target, parts = (target,), (value,)
            for dest, src in zip(target, parts, strict=True):
                validate_weight(key, dest, src)
                dest.copy_(src)
