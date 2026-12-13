"""Build Loom GPT-OSS policies and frozen references from Miles checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from loom.layers.linear import attach_configured_lora
from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss import GptOssLM, build_gpt_oss, configure_gpt_oss_training
from loom.models.gpt_oss.checkpoint import CHECKPOINT_ID, load_packed_snapshot
from loom.models.gpt_oss.experts import attach_expert_lora
from loom.models.gpt_oss.packed import PackedExperts
from loom.numerics import DType


def _load(checkpoint: str | Path, device: torch.device, *, packed: bool) -> GptOssLM:
    if checkpoint == CHECKPOINT_ID:
        return build_gpt_oss(
            "gpt-oss-20b",
            device,
            torch.bfloat16,
            "pretrained",
            expert_weights="mxfp4" if packed else "bf16",
        )
    if not checkpoint or not Path(checkpoint).is_dir():
        raise ValueError(f"Expected a local GPT-OSS checkpoint or {CHECKPOINT_ID}")

    from transformers import AutoConfig, GptOssForCausalLM, Mxfp4Config

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type != "gpt_oss":
        raise ValueError(f"Loom requires GPT-OSS, got {config.model_type}")
    config.use_cache = False
    quantization = getattr(config, "quantization_config", None)
    if quantization and quantization.get("quant_method") != "mxfp4":
        raise ValueError("Loom supports BF16 or MXFP4 GPT-OSS checkpoints")
    if (
        packed
        and quantization
        and (Path(checkpoint) / "model.safetensors.index.json").is_file()
    ):
        causal_lm = load_packed_snapshot(checkpoint, device)
    else:
        causal_lm, info = GptOssForCausalLM.from_pretrained(
            checkpoint,
            config=config,
            local_files_only=True,
            use_safetensors=True,
            quantization_config=Mxfp4Config(dequantize=True) if quantization else None,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
            attn_implementation="eager",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError(f"GPT-OSS checkpoint does not match its config: {info}")
    model = GptOssLM(causal_lm)
    model.base_model_name_or_path = str(checkpoint)
    return model


def _lora(args: Any) -> tuple[tuple[str, ...], LoRAConfig]:
    if args.lora_alpha != args.lora_rank:
        raise ValueError("Loom requires --lora-alpha equal to --lora-rank")
    if args.lora_type != "canonical_lora" or args.lora_dropout:
        raise ValueError("Loom requires canonical_lora with zero dropout")

    # Miles expands groups into HF paths, but accepts explicit leaves as well.
    # Layer-specific selectors would change the set of trainable weights.
    attention = GptOssLM.lora_attention_targets
    paths = {f"model.layers.*.self_attn.{name}": name for name in attention}
    for name in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
        paths[f"model.layers.*.mlp.experts.{name}"] = name
    targets = {paths.get(t, t) for t in args.hf_lora_targets or ()}
    selected = tuple(name for name in attention if name in targets)
    if selected not in ((), GptOssLM.lora_targets, attention):
        raise ValueError("Loom supports Q/V or Q/K/V/O attention LoRA")
    experts = targets.difference(attention, {"lm_head"})
    if experts:
        if experts not in (
            {"gate_up_proj", "down_proj"},
            {"gate_proj", "up_proj", "down_proj"},
        ):
            raise ValueError(f"Unsupported GPT-OSS LoRA targets: {sorted(experts)}")
        if not args.experts_shared_outer_loras:
            raise ValueError("Expert LoRA requires --experts-shared-outer-loras")
    return selected, LoRAConfig(
        rank=args.lora_rank,
        train_attn=bool(selected),
        train_mlp=bool(experts),
        train_unembed="lm_head" in targets,
    )


def _initialize_lora(model: nn.Module, method: str) -> None:
    if method == "kaiming":
        return  # Loom already uses kaiming_uniform_ for each A matrix.
    for name, p in model.named_parameters():
        if not p.requires_grad or not name.endswith((".lora_A.weight", "_A")):
            continue
        if method == "normal":
            nn.init.normal_(p, std=0.2)
        elif method == "xavier":
            # A bank of down projections has E independent [rank, width] matrices.
            bound = (6 / (p.size(-2) + p.size(-1))) ** 0.5
            nn.init.uniform_(p, -bound, bound)
        else:
            raise ValueError(f"Unknown LoRA A initialization {method}")


def build_model(
    args: Any, device: torch.device, *, reference: bool = False
) -> nn.Module:
    """Build the policy and reference with matching compute for their frozen bases."""
    if args.lora_adapter_path or args.multi_lora:
        raise ValueError("Loom supports one new LoRA adapter or a training checkpoint")
    adapter = _lora(args) if args.lora_rank and not reference else None
    major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 0
    accelerated = major in (9, 10)
    model = _load(
        args.ref_load if reference else args.hf_checkpoint,
        device,
        packed=accelerated and args.lora_rank > 0,
    )
    if reference:
        model.requires_grad_(False)
    elif adapter:
        model.lora_attention_targets, config = adapter
        attach_configured_lora(model, (config,), expert_bank=True)
        if config.train_mlp:
            for layer in model.backbone.layers:
                attach_expert_lora(layer.mlp.experts, config.rank)
        _initialize_lora(model, args.lora_A_init_method)
    # Native expert operands are prepared lazily, after FSDP placement.
    packed = isinstance(model.backbone.layers[0].mlp.experts, PackedExperts)
    experts = "eager"
    if major == 10:
        experts = "cute"
    elif major == 9 and args.lora_rank:
        experts = "fused" if packed else "grouped"
    configure_gpt_oss_training(
        model,
        attention="fa4"
        if accelerated and not model.backbone.config.attention_dropout
        else "eager",
        experts=experts,
        expert_compute=DType.MXFP4 if packed and major == 10 else DType.BF16,
        checkpoint_layers=not reference and args.backend.gradient_checkpointing,
        fuse_dense=accelerated and args.lora_rank > 0,
    )
    return model.train(not reference)
