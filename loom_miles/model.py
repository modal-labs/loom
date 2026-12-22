"""Build Loom policies and frozen references from Miles checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from loom.adapters import scaled_factors
from loom.flops import FlopBatch
from loom.hardware import require_training_gpu
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.linear import active_factor, attach_configured_lora
from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.deepseek_v41.checkpoint import DeepseekV41Preset
from loom.models.deepseek_v41.model import DeepseekV41
from loom.models.glm5.checkpoint import Glm5Preset
from loom.models.glm5.model import Glm5
from loom.models.gpt_oss import GptOss, build_gpt_oss
from loom.models.gpt_oss.checkpoint import load_packed_snapshot
from loom.models.gpt_oss.packed import PackedExperts
from loom.models.inkling2 import Inkling2, build_inkling2
from loom.models.inkling2.checkpoint import Inkling2Preset
from loom.models.qwen3 import Qwen3, load_pretrained
from loom.models.qwen3.checkpoint import Qwen3Preset
from loom.models.qwen3_5.checkpoint import HybridPreset
from loom.models.qwen3_5.loader import build_hybrid
from loom.models.qwen3_5.model import Qwen3_5
from loom.numerics import DType
from loom.parallelism import ExpertParallel, Parallelism, owned_expert_range
from loom.train import (
    DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS,
    ActivationCheckpointing,
    TrainingConfig,
    prepare_model,
)

from . import inkling2, qwen, routed
from .parallel import parallelism

type Policy = GptOss | Qwen3 | Inkling2 | Qwen3_5 | Glm5 | DeepseekV41


def _load(
    checkpoint: str | Path, device: torch.device, *, layout: Parallelism
) -> Policy:
    official = {preset.checkpoint: name for name, preset in PRESETS.items()}
    if name := official.get(str(checkpoint)):
        preset = PRESETS[name]
        if isinstance(preset, HybridPreset):
            return build_hybrid(
                preset, device, torch.bfloat16, "pretrained", parallelism=layout
            )
        if isinstance(PRESETS[name], Inkling2Preset):
            return build_inkling2(
                name, device, torch.bfloat16, "pretrained", parallelism=layout
            )
        if isinstance(preset, (Glm5Preset, DeepseekV41Preset)):
            return routed.build(preset, device, layout)
        if isinstance(PRESETS[name], Qwen3Preset):
            if layout.ep != 1:
                raise ValueError("Dense Qwen3 requires EP1")
            return load_pretrained(
                checkpoint, device, torch.bfloat16, revision=PRESETS[name].revision
            )
        return build_gpt_oss(
            name,
            device,
            torch.bfloat16,
            "pretrained",
            expert_weights="mxfp4",
            parallelism=layout,
        )
    if not checkpoint or not Path(checkpoint).is_dir():
        raise ValueError(
            f"Expected a local model checkpoint or one of {', '.join(official)}"
        )
    if preset := routed.local_preset(Path(checkpoint)):
        return routed.build(preset, device, layout, Path(checkpoint))

    from transformers import AutoConfig

    inkling2.register_configs()
    qwen.register_config()
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type in qwen.FAMILIES:
        if not (Path(checkpoint) / "model.safetensors.index.json").is_file():
            raise ValueError("Hybrid Qwen requires an indexed safetensors checkpoint")
        return build_hybrid(
            qwen.local_preset(config),
            device,
            torch.bfloat16,
            "pretrained",
            parallelism=layout,
            directory=Path(checkpoint),
        )
    if name := inkling2.PRESET_BY_TYPE.get(config.model_type):
        return build_inkling2(
            name,
            device,
            torch.bfloat16,
            "pretrained",
            parallelism=layout,
            directory=Path(checkpoint),
        )
    if config.model_type == "qwen3":
        if layout.ep != 1:
            raise ValueError("Dense Qwen3 requires EP1")
        return load_pretrained(checkpoint, device, torch.bfloat16)
    if config.model_type != "gpt_oss":
        raise ValueError(f"Unsupported model type {config.model_type}")
    config.use_cache = False
    quantization = getattr(config, "quantization_config", None)
    if quantization and quantization.get("quant_method") != "mxfp4":
        raise ValueError("Loom supports BF16 or MXFP4 GPT-OSS checkpoints")
    if quantization:
        if not (Path(checkpoint) / "model.safetensors.index.json").is_file():
            raise ValueError("Packed MXFP4 requires an indexed safetensors checkpoint")
        owned = owned_expert_range(config.num_local_experts, layout)
        model = load_packed_snapshot(checkpoint, device, expert_range=owned)
    else:
        model = GptOss(config, device="meta", dtype=torch.bfloat16)
        model.load_safetensors(checkpoint, device)
    model.base_model_name_or_path = str(checkpoint)
    return model


def _lora(args: Any, model: Policy) -> LoRAConfig:
    if args.lora_type != "canonical_lora" or args.lora_dropout:
        raise ValueError("Loom requires canonical_lora with zero dropout")

    if isinstance(model, Qwen3_5):
        return qwen.lora_config(args, model)
    if isinstance(model, (Glm5, DeepseekV41)):
        return routed.lora_config(args, model)
    if isinstance(model, Inkling2):
        targets: set[str] = set(args.hf_lora_targets or ())
        inkling2.validate_targets(targets)
        return LoRAConfig(
            rank=args.lora_rank,
            train_attn=targets.issuperset(inkling2.ATTENTION),
            train_mlp=False,
            train_unembed=inkling2.UNEMBED in targets,
            alpha=args.lora_alpha,
        )

    # Miles expands groups into HF paths, but accepts explicit leaves as well.
    # Layer-specific selectors would change the set of trainable weights.
    attention = model.lora_attention_targets
    paths = {f"model.layers.*.self_attn.{name}": name for name in attention}
    if isinstance(model, Qwen3):
        for name in model.lora_mlp_targets:
            paths[f"model.layers.*.mlp.{name}"] = name
    else:
        for name in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
            paths[f"model.layers.*.mlp.experts.{name}"] = name
    targets = {paths.get(t, t) for t in args.hf_lora_targets or ()}
    selected = tuple(name for name in attention if name in targets)
    if selected and selected != attention:
        raise ValueError("Attention LoRA requires all Q/K/V/O projections")
    mlp = targets.difference(attention, {"lm_head"})
    if mlp and isinstance(model, Qwen3):
        if mlp != set(model.lora_mlp_targets):
            raise ValueError("Qwen3 MLP LoRA requires gate, up and down projections")
    elif mlp:
        if mlp not in (
            {"gate_up_proj", "down_proj"},
            {"gate_proj", "up_proj", "down_proj"},
        ):
            raise ValueError(f"Unsupported GPT-OSS LoRA targets: {sorted(mlp)}")
        if not args.experts_shared_outer_loras:
            raise ValueError("Expert LoRA requires --experts-shared-outer-loras")
    return LoRAConfig(
        rank=args.lora_rank,
        train_attn=bool(selected),
        train_mlp=bool(mlp),
        train_unembed="lm_head" in targets,
        alpha=args.lora_alpha,
    )


@torch.no_grad()
def _initialize_lora(model: nn.Module, method: str) -> None:
    """Redraw dense A and shared expert factors. Per-expert factors stay zero."""
    if method not in ("kaiming", "normal", "xavier"):
        raise ValueError(f"Unknown LoRA A initialization {method}")
    if method == "kaiming":
        return  # Loom already draws each of these when attaching adapters.
    scales = scaled_factors(model)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        path, _, factor = name.rpartition(".")
        owner = model.get_submodule(path) if path else model
        if isinstance(owner, ExpertLoRA):
            if factor not in ExpertLoRA.RANDOM_FACTORS or not owner.rank:
                continue
            target = active_factor(p, owner.rank, -2 if factor.endswith("_A") else -1)
        elif name.endswith(".lora_A.weight"):
            parent_path = path.rpartition(".")[0]
            parent = model.get_submodule(parent_path) if parent_path else model
            rank = getattr(parent, "rank", p.size(0))
            if not rank:
                continue
            target = active_factor(p, rank, -2)
        else:
            continue
        if method == "normal":
            nn.init.normal_(target, std=0.2)
        else:
            bound = (6 / (target.size(-2) + target.size(-1))) ** 0.5
            nn.init.uniform_(target, -bound, bound)
        if p in scales:
            target.mul_(scales[p])


def _load_policy(args: Any, device: torch.device, *, reference: bool) -> Policy:
    """Load checkpoint tensors and apply the requested trainable targets."""
    if args.lora_adapter_path:
        raise ValueError("Use --load to resume a Loom training checkpoint")
    model = _load(
        args.ref_load if reference else args.hf_checkpoint,
        device,
        layout=parallelism(args.backend),
    )
    adapter = _lora(args, model) if args.lora_rank and not reference else None
    if isinstance(model, Qwen3_5) and not (reference or adapter):
        raise ValueError("Hybrid Qwen training requires --lora-rank")
    quantized = (
        isinstance(model, (Inkling2, Glm5, DeepseekV41))
        or (isinstance(model, Qwen3) and model.fp8)
        or (
            isinstance(model, GptOss)
            and isinstance(model.expert_banks()[0], PackedExperts)
        )
    )
    if quantized and not (reference or adapter):
        raise ValueError("Quantized training requires --lora-rank")
    if reference:
        model.requires_grad_(False)
    elif adapter:
        adapters = (adapter,) * (getattr(args, "multi_lora_n_adapters", 0) or 1)
        if isinstance(model, (Glm5, DeepseekV41)):
            # Neither Megatron nor SGLang adapts these routed expert banks.
            attach_configured_lora(model, adapters)
        else:
            model.attach_adapters(adapters)
        _initialize_lora(model, args.lora_A_init_method)
    return model.train(not reference)


def build_model(
    args: Any,
    device: torch.device,
    *,
    reference: bool = False,
    expert_parallel: ExpertParallel | None = None,
) -> Policy:
    """Build the policy and frozen reference with matching native kernels."""
    family = require_training_gpu(device)
    layout = parallelism(args.backend)
    if (expert_parallel.group.size() if expert_parallel else 1) != layout.ep:
        raise ValueError("Miles expert group does not match the requested EP size")
    model = _load_policy(args, device, reference=reference)
    if (
        isinstance(model, GptOss)
        and family == "hopper"
        and not (args.lora_rank or reference)
    ):
        raise ValueError("Full expert training requires Blackwell. Use LoRA on Hopper.")
    if (
        isinstance(model, (GptOss, Qwen3, Qwen3_5))
        and model.backbone.config.attention_dropout
    ):
        raise ValueError("Loom FA4 requires zero attention dropout")
    packed = isinstance(model, GptOss) and isinstance(
        model.expert_banks()[0], PackedExperts
    )
    checkpointing = None
    if not reference:
        if args.backend.gradient_checkpointing:
            checkpointing = ActivationCheckpointing.LAYER
        else:
            checkpointing = ActivationCheckpointing.PREACT_MXFP8
    # Miles owns the process groups and supplies the actual padded size per batch.
    prepare_model(
        model,
        TrainingConfig(
            parallelism=layout,
            microbatch_tokens=None,
            moe_cuda_graph_max_tokens=0
            if reference
            else getattr(
                args.backend,
                "moe_cuda_graph_max_tokens",
                DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS,
            ),
            expert_compute=DType.MXFP4
            if packed and family == "blackwell"
            else DType.BF16,
            activation_checkpointing=checkpointing,
        ),
        expert_parallel=expert_parallel,
    )
    return model


def policy_tflops(
    model: Policy,
    world_size: int,
    seq_lens: list[int],
    *,
    forward_only: bool = False,
) -> float:
    """Miles supplies global unpadded lengths and expects per-GPU policy TFLOPs."""
    adapters = model.lora_adapters
    # Every token uses one adapter of the same rank and targets, regardless of slot.
    if adapters and (adapters[0] is None or any(a != adapters[0] for a in adapters)):
        raise ValueError("Miles FLOP accounting requires uniform adapters")
    batch = FlopBatch(
        lengths=tuple(seq_lens),
        lora=adapters[0] if adapters else None,
        forward_only=forward_only,
    )
    return model.flop_count(batch).total / world_size / 1e12
