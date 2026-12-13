"""Build a model from a preset or an external factory."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from inspect import signature
from typing import TYPE_CHECKING, Literal, Unpack, overload

import torch
from torch import nn
from typing_extensions import TypedDict

from ..flops import require_flop_count
from ..layers import attach_lora
from ..layers.lora_config import LoRAConfig
from ..numerics import DType, ParameterNumerics
from ..parallelism import Parallelism
from .base import Model, ModelPreset
from .deepseek_v41.checkpoint import PRESETS as _deepseek_v41
from .gpt_oss.checkpoint import PRESETS as _gpt_oss
from .inkling2.checkpoint import PRESETS as _inkling2
from .qwen3.checkpoint import PRESETS as _qwen3
from .qwen3_5.checkpoint import PRESETS as _qwen3_5
from .qwen4.checkpoint import PRESETS as _qwen4

if TYPE_CHECKING:
    from .deepseek_v41.model import DeepseekV41
    from .gpt_oss import GptOss
    from .inkling2 import Inkling2
    from .qwen3 import Qwen3
    from .qwen3_5.model import Qwen3_5
    from .qwen3_5.sparse import Qwen3_5Moe
    from .qwen4.model import Qwen4Moe

PRESETS: dict[str, ModelPreset] = {
    **_gpt_oss,
    **_qwen3,
    **_inkling2,
    **_qwen3_5,
    **_qwen4,
    **_deepseek_v41,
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


class _ModelOptions(TypedDict, total=False, closed=True):
    device: str | torch.device
    dtype: torch.dtype | DType
    lora_rank: int
    max_lora_rank: int | None
    num_adapters: int
    lora_adapters: Sequence[LoRAConfig | dict] | None
    weights: str
    expert_weights: str | None
    numerics: dict[str, ParameterNumerics | dict] | None
    parallelism: Parallelism | None


@overload
def build_model(
    name: Literal["gpt-oss-20b", "gpt-oss-120b"], **kwargs: Unpack[_ModelOptions]
) -> GptOss: ...
@overload
def build_model(
    name: Literal["qwen3-4b", "qwen3-8b", "qwen3-4b-fp8", "qwen3-8b-fp8"],
    **kwargs: Unpack[_ModelOptions],
) -> Qwen3: ...
@overload
def build_model(
    name: Literal["inkling-2-mini", "inkling-2-small"], **kwargs: Unpack[_ModelOptions]
) -> Inkling2: ...
@overload
def build_model(
    name: Literal[
        "qwen3.5-0.8b",
        "qwen3.5-2b",
        "qwen3.5-4b",
        "qwen3.5-9b",
        "qwen3.5-9b-base",
        "qwen3.5-27b",
        "qwen3.6-27b",
        "qwen3.8-27b",
    ],
    **kwargs: Unpack[_ModelOptions],
) -> Qwen3_5: ...
@overload
def build_model(
    name: Literal[
        "qwen3.5-35b-a3b", "qwen3.5-122b-a10b", "qwen3.5-397b-a17b", "qwen3.6-35b-a3b"
    ],
    **kwargs: Unpack[_ModelOptions],
) -> Qwen3_5Moe: ...
@overload
def build_model(
    name: Literal["qwen4-35b-a3b"],
    **kwargs: Unpack[_ModelOptions],
) -> Qwen4Moe: ...
@overload
def build_model(
    name: Literal["deepseek-v4.1-flash", "deepseek-v4.1-flash-1017"],
    **kwargs: Unpack[_ModelOptions],
) -> DeepseekV41: ...
@overload
def build_model(name: str, **kwargs: Unpack[_ModelOptions]) -> nn.Module: ...


def build_model(
    name: str,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | DType = torch.bfloat16,
    lora_rank: int = 0,
    max_lora_rank: int | None = None,
    num_adapters: int = 1,
    lora_adapters: Sequence[LoRAConfig | dict] | None = None,
    weights: str = "random",
    expert_weights: str | None = None,
    numerics: dict[str, ParameterNumerics | dict] | None = None,
    parallelism: Parallelism | None = None,
) -> nn.Module:
    """Build a preset or 'module:factory'. A factory receives device and dtype keywords.

    A positive lora_rank creates identical adapters on all preset targets.
    Use lora_adapters to choose ranks and targets separately for each adapter.
    Set max_lora_rank to reserve num_adapters empty, reusable indices instead.

    A factory returns a PyTorch module with a positive int vocab_size and forward(ids)
    producing [batch, sequence, vocab] logits. It must implement flop_count(batch)
    for MFU reporting. It can expose lora_targets to opt in
    to Loom's linear adapters. Only pretrained loads receive a weights keyword.
    Numerics rules use canonical parameter names. Parallelism describes the
    intended trainer layout; the trainer owns distributed initialization.
    """
    if parallelism is not None:
        parallelism.validate_runtime()
    configs = ()
    if max_lora_rank is not None:
        if type(max_lora_rank) is not int or max_lora_rank < 1:
            raise ValueError("max_lora_rank must be a positive integer")
        if lora_rank or lora_adapters is not None:
            raise ValueError(
                "max_lora_rank is exclusive with lora_rank and lora_adapters"
            )
        lora_rank = max_lora_rank
    if lora_adapters is not None:
        if not lora_adapters or lora_rank or num_adapters != 1:
            raise ValueError(
                "lora_adapters specifies rank, count and targets for each slot"
            )
        preset = PRESETS.get(name)
        defaults = {"train_mlp": preset.supports_mlp_lora} if preset else {}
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
    if expert_weights is not None and (
        name not in _gpt_oss
        or weights != "pretrained"
        or expert_weights not in {"mxfp4", "bf16"}
    ):
        raise ValueError("expert_weights selects mxfp4 or bf16 for pretrained GPT-OSS")
    if expert_weights == "mxfp4" and not lora_rank:
        raise ValueError("packed MXFP4 experts require LoRA with frozen expert weights")
    device = torch.device(device)
    if ":" in name:
        model = _custom_model(name, device, dtype, weights)
    elif name in _deepseek_v41:
        from .deepseek_v41.loader import build_deepseek

        if not lora_rank and device.type != "meta":
            raise ValueError("DeepSeek V4.1 uses a frozen base and requires LoRA")
        model = build_deepseek(_deepseek_v41[name], device, dtype, weights, parallelism)
    elif name in _gpt_oss:
        from .gpt_oss import build_gpt_oss

        model = build_gpt_oss(
            name,
            device,
            dtype,
            weights,
            expert_weights=expert_weights,
            parallelism=parallelism,
        )
    elif name in _inkling2:
        from .inkling2 import build_inkling2

        if not lora_rank and device.type != "meta":
            raise ValueError("Inkling 2 uses a frozen base and requires LoRA")
        if not configs and lora_rank:
            configs = (LoRAConfig(lora_rank, train_mlp=False),) * num_adapters
        if any(c.train_mlp for c in configs):
            raise ValueError("Inkling 2 LoRA supports attention and unembed only")
        model = build_inkling2(name, device, dtype, weights, parallelism=parallelism)
    elif hybrid := _qwen3_5.get(name) or _qwen4.get(name):
        from .qwen3_5.loader import build_hybrid

        if not lora_rank and device.type != "meta":
            raise ValueError("Hybrid Qwen uses a frozen base and requires LoRA")
        model = build_hybrid(hybrid, device, dtype, weights, parallelism=parallelism)
    elif name in _qwen3:
        from .qwen3 import build_qwen3

        if _qwen3[name].fp8 and not lora_rank and device.type != "meta":
            raise ValueError("Qwen3 FP8 uses a frozen base and requires LoRA")
        if parallelism is not None and parallelism.ep > 1:
            raise ValueError(f"{name} has no experts and requires EP1")
        model = build_qwen3(name, device, dtype, weights)
    else:
        raise ValueError(
            f"Unknown model {name!r}. Use module:factory or a preset from {MODEL_NAMES}"
        )
    if num_adapters > 1 and not isinstance(model, Model):
        if "adapter_slots" not in signature(model.forward).parameters:
            raise ValueError(
                "custom multi-adapter models must accept adapter_slots in forward "
                "and route their LoRA layers, or inherit from loom.models.Model"
            )
    if parallelism is not None and parallelism.cp > 1:
        if not getattr(model, "supports_context_parallel", False):
            raise ValueError(f"Model {name} does not support context parallelism")
    if lora_rank:
        attach = getattr(model, "attach_adapters", None)
        if max_lora_rank is not None and not isinstance(model, Model):
            raise ValueError("Dynamic adapters require a loom.models.Model")
        if attach is not None:
            attach(configs or (LoRAConfig(lora_rank),) * num_adapters)
        elif configs or max_lora_rank is not None:
            from ..layers.linear import attach_configured_lora

            attach_configured_lora(
                model, configs or (LoRAConfig(lora_rank),) * num_adapters
            )
        else:
            attach_lora(model, lora_rank, num_adapters=num_adapters)
        if max_lora_rank is not None:
            from ..adapters import set_adapter_layout

            assert isinstance(model, Model)
            model.max_lora_rank = max_lora_rank
            model.ddp_find_unused_parameters = True
            set_adapter_layout(model, (None,) * num_adapters)
    if numerics is not None:
        from ..parameter_policy import configure_parameter_numerics

        configure_parameter_numerics(model, numerics, parallelism=parallelism)
    return model.train()
