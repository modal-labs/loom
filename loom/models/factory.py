"""Build a model from a preset or an external factory."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from inspect import signature
from typing import TYPE_CHECKING, Literal, Unpack, overload

import torch
from torch import nn
from typing_extensions import TypedDict

from ..layers import attach_lora
from ..layers.lora_config import LoRAConfig
from ..numerics import DType, ParameterNumerics
from ..parallelism import Parallelism
from .base import BenchmarkLM

if TYPE_CHECKING:
    from .gpt_oss import GptOssLM

GPT_OSS_PRESETS = {"gpt-oss-20b"}
MODEL_NAMES = tuple(sorted(GPT_OSS_PRESETS))


def resolve_lora_scope(
    name: str,
    rank: int,
    scope: str | None,
    *,
    parallelism: Parallelism | None = None,
) -> str | None:
    """Presets using CP or EP adapt attention, the MLP and unembedding by default."""
    if (
        scope is None
        and rank > 0
        and name in MODEL_NAMES
        and parallelism is not None
        and (parallelism.cp > 1 or parallelism.ep > 1)
    ):
        return "tinker"
    if scope == "tinker" and rank > 0:
        return scope
    if name in GPT_OSS_PRESETS and rank > 0 and scope in (None, "all", "qv"):
        return scope or "all"
    if scope is not None:
        raise ValueError(
            "lora_scope must be all or qv and requires GPT-OSS with a positive LoRA rank"
        )
    return None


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
    return model


class _ModelOptions(TypedDict, total=False, closed=True):
    device: str | torch.device
    dtype: torch.dtype | DType
    lora_rank: int
    num_adapters: int
    lora_scope: str | None
    lora_adapters: Sequence[LoRAConfig | dict] | None
    weights: str
    expert_weights: str | None
    numerics: dict[str, ParameterNumerics | dict] | None
    parallelism: Parallelism | None


@overload
def build_model(
    name: Literal["gpt-oss-20b"], **kwargs: Unpack[_ModelOptions]
) -> GptOssLM: ...
@overload
def build_model(name: str, **kwargs: Unpack[_ModelOptions]) -> nn.Module: ...


def build_model(
    name: str,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | DType = torch.bfloat16,
    lora_rank: int = 0,
    num_adapters: int = 1,
    lora_scope: str | None = None,
    lora_adapters: Sequence[LoRAConfig | dict] | None = None,
    weights: str = "random",
    expert_weights: str | None = None,
    numerics: dict[str, ParameterNumerics | dict] | None = None,
    parallelism: Parallelism | None = None,
) -> nn.Module:
    """Build a preset or 'module:factory'. A factory receives device and dtype keywords.

    A factory returns a PyTorch module with a positive int vocab_size and forward(ids)
    producing [batch, sequence, vocab] logits. It can expose lora_targets to opt in
    to Loom's linear adapters. Only pretrained loads receive a weights keyword.
    Numerics rules use canonical parameter names. Parallelism describes the
    intended trainer layout; the trainer owns distributed initialization.
    """
    if parallelism is not None:
        parallelism.validate_runtime()
    configs = ()
    if lora_adapters is not None:
        if (
            not lora_adapters
            or lora_rank
            or num_adapters != 1
            or lora_scope is not None
        ):
            raise ValueError(
                "lora_adapters specifies rank, count and targets for each slot"
            )
        configs = tuple(
            c if isinstance(c, LoRAConfig) else LoRAConfig(**c) for c in lora_adapters
        )
        num_adapters, lora_scope, lora_rank = (
            len(configs),
            "tinker",
            max(c.rank for c in configs),
        )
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
    lora_scope = resolve_lora_scope(
        name, lora_rank, lora_scope, parallelism=parallelism
    )
    if weights not in ("random", "pretrained"):
        raise ValueError("weights must be random or pretrained")
    if expert_weights is not None and (
        name != "gpt-oss-20b"
        or weights != "pretrained"
        or expert_weights not in {"mxfp4", "bf16"}
    ):
        raise ValueError(
            "expert_weights selects mxfp4 or bf16 for pretrained gpt-oss-20b"
        )
    if expert_weights == "mxfp4" and not lora_rank:
        raise ValueError("packed MXFP4 experts require LoRA with frozen expert weights")
    device = torch.device(device)
    preset = None
    if ":" in name:
        model = _custom_model(name, device, dtype, weights)
    elif name in GPT_OSS_PRESETS:
        from .gpt_oss import build_gpt_oss

        model = preset = build_gpt_oss(
            name,
            device,
            dtype,
            weights,
            expert_weights=expert_weights,
            parallelism=parallelism,
        )
    else:
        raise ValueError(
            f"Unknown model {name!r}. Use module:factory or a preset from {MODEL_NAMES}"
        )
    if num_adapters > 1 and not isinstance(model, BenchmarkLM):
        if "adapter_slots" not in signature(model.forward).parameters:
            raise ValueError(
                "custom multi-adapter models must accept adapter_slots in forward "
                "and route their LoRA layers, or inherit BenchmarkLM"
            )
    if parallelism is not None and parallelism.cp > 1:
        if not getattr(model, "supports_context_parallel", False):
            raise ValueError(f"Model {name} does not support context parallelism")
        configure_cp = getattr(model, "configure_context_parallel", None)
        if configure_cp is not None:
            configure_cp()
    if lora_scope == "tinker":
        from ..layers.linear import attach_configured_lora

        configs = configs or (LoRAConfig(lora_rank),) * num_adapters
        attach_configured_lora(model, configs, expert_bank=name in GPT_OSS_PRESETS)
        if preset is not None and any(c.train_mlp for c in configs):
            from .gpt_oss.experts import attach_expert_lora

            ranks = tuple(c.rank if c.train_mlp else 0 for c in configs)
            for layer in preset.backbone.layers:
                attach_expert_lora(
                    layer.mlp.experts,
                    max(ranks),
                    num_adapters=len(ranks),
                    slot_ranks=ranks,
                )
        setattr(model, "lora_scope", "tinker")
    elif lora_scope:
        from .gpt_oss import attach_gpt_oss_lora

        assert preset is not None
        attach_gpt_oss_lora(preset, lora_rank, lora_scope, num_adapters=num_adapters)
    elif lora_rank:
        attach_lora(model, lora_rank, num_adapters=num_adapters)
    if numerics is not None:
        from ..parameter_policy import configure_parameter_numerics

        configure_parameter_numerics(model, numerics, parallelism=parallelism)
    return model.train()
