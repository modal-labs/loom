"""Build Loom GPT-OSS policies and frozen references from Miles checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from loom.hardware import require_training_gpu
from loom.layers.linear import attach_configured_lora
from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss import GptOssLM, build_gpt_oss, configure_gpt_oss_training
from loom.models.gpt_oss.checkpoint import CHECKPOINT_ID, load_packed_snapshot
from loom.models.gpt_oss.experts import attach_expert_lora
from loom.models.gpt_oss.packed import PackedExperts
from loom.numerics import DType
from loom.parallelism import ExpertParallel, Parallelism, default_ep_backend

from .parallel import parallelism


def _load(
    checkpoint: str | Path, device: torch.device, *, layout: Parallelism
) -> GptOssLM:
    if checkpoint == CHECKPOINT_ID:
        return build_gpt_oss(
            "gpt-oss-20b",
            device,
            torch.bfloat16,
            "pretrained",
            expert_weights="mxfp4",
            parallelism=layout,
        )
    if not checkpoint or not Path(checkpoint).is_dir():
        raise ValueError(f"Expected a local GPT-OSS checkpoint or {CHECKPOINT_ID}")

    from transformers import AutoConfig, GptOssForCausalLM

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type != "gpt_oss":
        raise ValueError(f"Loom requires GPT-OSS, got {config.model_type}")
    config.use_cache = False
    quantization = getattr(config, "quantization_config", None)
    if quantization and quantization.get("quant_method") != "mxfp4":
        raise ValueError("Loom supports BF16 or MXFP4 GPT-OSS checkpoints")
    if quantization:
        if not (Path(checkpoint) / "model.safetensors.index.json").is_file():
            raise ValueError("Packed MXFP4 requires an indexed safetensors checkpoint")
        owned = None
        if layout.ep > 1:
            count, remainder = divmod(config.num_local_experts, layout.ep)
            if remainder:
                raise ValueError("EP must evenly divide the number of experts")
            start = torch.distributed.get_rank() % layout.ep * count
            owned = (start, start + count)
        causal_lm = load_packed_snapshot(checkpoint, device, expert_range=owned)
    else:
        loaded = GptOssForCausalLM.from_pretrained(
            checkpoint,
            config=config,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
            attn_implementation="eager",
            output_loading_info=True,
        )
        if not isinstance(loaded, tuple):
            raise RuntimeError("Transformers did not return checkpoint loading info")
        causal_lm, info = loaded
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


def _load_policy(args: Any, device: torch.device, *, reference: bool) -> GptOssLM:
    """Load checkpoint tensors and apply the requested trainable targets."""
    if args.lora_adapter_path or args.multi_lora:
        raise ValueError("Loom supports one new LoRA adapter or a training checkpoint")
    adapter = _lora(args) if args.lora_rank and not reference else None
    model = _load(
        args.ref_load if reference else args.hf_checkpoint,
        device,
        layout=parallelism(args.backend),
    )
    if isinstance(model.backbone.layers[0].mlp.experts, PackedExperts) and not (
        reference or adapter
    ):
        raise ValueError("Quantized GPT-OSS training requires --lora-rank")
    if reference:
        model.requires_grad_(False)
    elif adapter:
        model.lora_attention_targets, config = adapter
        attach_configured_lora(model, (config,), expert_bank=True)
        if config.train_mlp:
            for layer in model.backbone.layers:
                attach_expert_lora(layer.mlp.experts, config.rank)
        _initialize_lora(model, args.lora_A_init_method)
    return model.train(not reference)


def build_model(
    args: Any,
    device: torch.device,
    *,
    reference: bool = False,
    expert_parallel: ExpertParallel | None = None,
) -> GptOssLM:
    """Build the policy and frozen reference with matching native kernels."""
    family = require_training_gpu(device)
    layout = parallelism(args.backend)
    if (expert_parallel.group.size() if expert_parallel else 1) != layout.ep:
        raise ValueError("Miles expert group does not match the requested EP size")
    if family == "hopper" and not (args.lora_rank or reference):
        raise ValueError("Full expert training requires Blackwell. Use LoRA on Hopper.")
    model = _load_policy(args, device, reference=reference)
    if model.backbone.config.attention_dropout:
        raise ValueError("Loom FA4 requires zero attention dropout")
    packed = isinstance(model.backbone.layers[0].mlp.experts, PackedExperts)
    experts = "cute" if family == "blackwell" else ("fused" if packed else "grouped")
    configure_gpt_oss_training(
        model,
        attention="fa4",
        experts=experts,
        expert_compute=DType.MXFP4 if packed and experts == "cute" else DType.BF16,
        checkpoint_layers=not reference and args.backend.gradient_checkpointing,
        fuse_dense=bool(args.lora_rank),
    )
    if layout.cp > 1:
        model.configure_context_parallel("fa4")
    if expert_parallel is not None:
        # Miles supplies the actual padded token count with each microbatch.
        model.configure_expert_parallel(
            expert_parallel, backend=default_ep_backend(layout.ep)
        )
    return model
