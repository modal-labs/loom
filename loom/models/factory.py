"""Build a model from a preset or an external factory."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from inspect import signature
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..flops import require_flop_count
from ..layers import attach_lora
from ..layers.lora_config import LoRAConfig
from ..numerics import DType, ParameterNumerics
from ..parallelism import Parallelism, SupportsContextParallel
from .base import Model, ModelPreset
from .deepseek_v41.checkpoint import PRESETS as _deepseek_v41
from .glm5.checkpoint import PRESETS as _glm5
from .gpt_oss.checkpoint import PRESETS as _gpt_oss
from .inkling2.checkpoint import PRESETS as _inkling2
from .kimi_k2.checkpoint import PRESETS as _kimi_k2
from .kimi_k3.checkpoint import PRESETS as _kimi_k3
from .mistral5.checkpoint import PRESETS as _mistral5
from .muse_glimmer.checkpoint import PRESETS as _muse_glimmer
from .qwen3.checkpoint import PRESETS as _qwen3
from .qwen3_5.checkpoint import PRESETS as _qwen3_5
from .qwen4.checkpoint import PRESETS as _qwen4

PRESETS: dict[str, ModelPreset] = {
    **_gpt_oss,
    **_qwen3,
    **_inkling2,
    **_qwen3_5,
    **_qwen4,
    **_deepseek_v41,
    **_kimi_k2,
    **_kimi_k3,
    **_glm5,
    **_mistral5,
    **_muse_glimmer,
}
MODEL_NAMES = tuple(PRESETS)


def _custom_model(
    spec: str, device: torch.device, dtype: torch.dtype, weights: str
) -> nn.Module:
    module_name, factory_name = spec.split(":", 1)
    if not module_name or not factory_name.isidentifier():
        raise ValueError(
            "Custom models use an import path such as mypackage.model:build"
        )
    factory = getattr(import_module(module_name), factory_name, None)
    if not callable(factory):
        raise ValueError(f"Model factory {spec!r} must be callable")
    kwargs: dict[str, object] = dict(device=device, dtype=dtype)
    if weights == "pretrained":
        kwargs["weights"] = weights
        try:
            signature(factory).bind(**kwargs)
        except TypeError as error:
            raise ValueError(
                f"{spec} must accept a weights keyword to load pretrained weights"
            ) from error
    model = factory(**kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"{spec} must return a torch.nn.Module")
    vocab_size = getattr(model, "vocab_size", None)
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError(f"{spec} must expose a positive integer vocab_size")
    require_flop_count(model)
    return model


def build_model(
    name: str,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | DType = torch.bfloat16,
    lora_rank: int = 0,
    max_lora_rank: int | None = None,
    max_lora_config: LoRAConfig | None = None,
    num_adapters: int = 1,
    lora_adapters: Sequence[LoRAConfig | dict] | None = None,
    weights: str = "random",
    directory: str | Path | None = None,
    expert_weights: str | None = None,
    numerics: dict[str, ParameterNumerics | dict] | None = None,
    parallelism: Parallelism | None = None,
) -> nn.Module:
    """Build a preset or 'module:factory'. A factory receives device and dtype keywords.

    A positive lora_rank creates identical adapters on all preset targets.
    Use lora_adapters to choose ranks and targets separately for each adapter.

    To add adapters later, reserve space with num_adapters and max_lora_rank.
    Use max_lora_config instead of max_lora_rank if you also want to limit
    which layers adapters can train.

    For a pretrained preset, pass directory to load a local snapshot of the
    checkpoint. Without it, Loom downloads the preset's pinned revision.

    A factory returns a PyTorch module with a positive int vocab_size and forward(ids)
    producing [batch, sequence, vocab] logits. It must implement flop_count(batch)
    for MFU reporting. It can expose lora_targets to opt in
    to Loom's linear adapters. Only pretrained loads receive a weights keyword.
    Numerics rules use canonical parameter names. Parallelism describes the
    intended trainer layout. Custom CP models implement configure_context_parallel()
    and accept a per-document zigzag context_parallel shard in forward.
    """
    if parallelism is not None:
        parallelism.validate_runtime()
    configs = ()
    if max_lora_rank is not None:
        if type(max_lora_rank) is not int or max_lora_rank < 1:
            raise ValueError("max_lora_rank must be a positive integer")
        if max_lora_config is not None:
            raise ValueError("Specify only one of max_lora_rank and max_lora_config")
        max_lora_config = LoRAConfig(max_lora_rank)
    if max_lora_config is not None:
        if (
            not isinstance(max_lora_config, LoRAConfig)
            or max_lora_config.alpha is not None
        ):
            raise ValueError(
                "max_lora_config must be a LoRAConfig without a per-adapter alpha"
            )
        if lora_rank or lora_adapters is not None:
            raise ValueError(
                "max_lora_rank and max_lora_config are exclusive with lora_rank and lora_adapters"
            )
        lora_rank = max_lora_config.rank
    if lora_adapters is not None:
        if not lora_adapters or lora_rank or num_adapters != 1:
            raise ValueError(
                "lora_adapters specifies rank, count and targets for each slot"
            )
        preset = PRESETS.get(name)
        defaults: dict[str, Any] = (
            {"train_mlp": preset.supports_mlp_lora} if preset else {}
        )
        configs = tuple(
            c if isinstance(c, LoRAConfig) else LoRAConfig(**{**defaults, **c})
            for c in lora_adapters
        )
        num_adapters = len(configs)
        lora_rank = max(c.rank for c in configs)
    if (
        type(num_adapters) is not int
        or num_adapters < 1
        or (num_adapters > 1 and not lora_rank)
    ):
        raise ValueError(
            "num_adapters must be positive and multiple adapters require a LoRA rank"
        )
    if lora_rank < 0:
        raise ValueError("lora_rank must be nonnegative")
    if isinstance(dtype, DType):
        dtype = dtype.as_torch()
    if weights not in ("random", "pretrained"):
        raise ValueError("weights must be random or pretrained")
    if directory is not None:
        if weights != "pretrained":
            raise ValueError("directory requires weights='pretrained'")
        if ":" in name:
            raise ValueError("directory is supported only for model presets")
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"Expected a local checkpoint directory: {directory}")
    if expert_weights is not None and (
        name not in _gpt_oss
        or weights != "pretrained"
        or expert_weights not in {"mxfp4", "bf16"}
    ):
        raise ValueError("expert_weights selects mxfp4 or bf16 for pretrained GPT-OSS")
    if expert_weights == "mxfp4" and not lora_rank:
        raise ValueError("packed MXFP4 experts require LoRA with frozen expert weights")
    device = torch.device(device)
    preset = PRESETS.get(name)
    if (
        preset is not None
        and not preset.supports_full_finetuning
        and not lora_rank
        and device.type != "meta"
    ):
        raise ValueError(f"{name} uses a frozen base and requires LoRA")
    if (
        preset is not None
        and not preset.has_experts
        and parallelism is not None
        and parallelism.ep > 1
    ):
        raise ValueError(f"{name} has no experts and requires EP1")
    if ":" in name:
        model = _custom_model(name, device, dtype, weights)
    elif name in _kimi_k2:
        from .kimi_k2.loader import build_kimi_k2

        model = build_kimi_k2(
            _kimi_k2[name], device, dtype, weights, parallelism, directory
        )
    elif name in _kimi_k3:
        from .kimi_k3.loader import build_kimi

        model = build_kimi(
            _kimi_k3[name], device, dtype, weights, parallelism, directory
        )
    elif name in _mistral5:
        from .mistral5.loader import build_mistral5

        model = build_mistral5(
            _mistral5[name], device, dtype, weights, parallelism, directory
        )
    elif name in _glm5:
        from .glm5.loader import build_glm5

        model = build_glm5(_glm5[name], device, dtype, weights, parallelism, directory)
    elif name in _deepseek_v41:
        from .deepseek_v41.loader import build_deepseek

        model = build_deepseek(
            _deepseek_v41[name], device, dtype, weights, parallelism, directory
        )
    elif name in _gpt_oss:
        from .gpt_oss import build_gpt_oss

        model = build_gpt_oss(
            name,
            device,
            dtype,
            weights,
            expert_weights=expert_weights,
            parallelism=parallelism,
            directory=directory,
        )
    elif name in _inkling2:
        from .inkling2 import build_inkling2

        model = build_inkling2(
            name, device, dtype, weights, parallelism=parallelism, directory=directory
        )
    elif hybrid := _qwen3_5.get(name) or _qwen4.get(name):
        from .qwen3_5.loader import build_hybrid

        model = build_hybrid(
            hybrid, device, dtype, weights, parallelism=parallelism, directory=directory
        )
    elif name in _muse_glimmer:
        from .muse_glimmer.loader import build_muse_glimmer

        model = build_muse_glimmer(
            _muse_glimmer[name], device, dtype, weights, directory
        )
    elif name in _qwen3:
        from .qwen3 import build_qwen3

        model = build_qwen3(name, device, dtype, weights, directory=directory)
    else:
        raise ValueError(
            f"Unknown model {name!r}. Use module:factory or a preset from {MODEL_NAMES}"
        )
    if not lora_rank and preset is not None and preset.supports_full_finetuning:
        assert isinstance(model, Model)
        excluded = model.full_finetuning_exclusions()
        for param in model.parameters():
            param.requires_grad_(param not in excluded)
    if num_adapters > 1 and not isinstance(model, Model):
        if "adapter_slots" not in signature(model.forward).parameters:
            raise ValueError(
                "custom multi-adapter models must accept adapter_slots in forward "
                "and route their LoRA layers, or inherit from loom.models.Model"
            )
    if parallelism is not None and parallelism.cp > 1:
        if not isinstance(model, (Model, SupportsContextParallel)):
            raise ValueError(f"Model {name} does not support context parallelism")
    if lora_rank:
        attach = getattr(model, "attach_adapters", None)
        if max_lora_config is not None:
            if not isinstance(model, Model):
                raise ValueError("Dynamic adapters require a loom.models.Model")
            configs = (max_lora_config,) * num_adapters
        if attach is not None:
            attach(configs or (LoRAConfig(lora_rank),) * num_adapters)
        elif configs:
            from ..layers.linear import attach_configured_lora

            attach_configured_lora(model, configs)
        else:
            attach_lora(model, lora_rank, num_adapters=num_adapters)
        if max_lora_config is not None:
            from ..adapters import set_adapter_layout

            assert isinstance(model, Model)
            model.max_lora_config = max_lora_config
            model.max_lora_rank = max_lora_config.rank
            set_adapter_layout(model, (None,) * num_adapters)
    if numerics is not None:
        from ..parameter_policy import configure_parameter_numerics

        configure_parameter_numerics(model, numerics, parallelism=parallelism)
    return model.train()
