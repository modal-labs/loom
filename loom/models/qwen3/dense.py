"""Install fast Qwen3 training operations without changing checkpoint keys."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3Attention,
    Qwen3MLP,
    Qwen3RMSNorm,
    eager_attention_forward,
)

from loom.layers.linear import project_lora_qkv
from loom.numerics import DType

if TYPE_CHECKING:
    from .model import Backbone


def _norm(self: Qwen3RMSNorm, hidden_states: Tensor) -> Tensor:
    from loom.kernels.attention.rms_rope import frozen_rms_norm

    return frozen_rms_norm(hidden_states, self.weight, self.variance_epsilon)


def _attention(
    self: Qwen3Attention,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    from loom.kernels.attention.rms_rope import frozen_rms_norm

    if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
        return getattr(self, "_loom_original_forward")(
            hidden_states, position_embeddings, attention_mask, **kwargs
        )
    q, k, v = project_lora_qkv(hidden_states, (self.q_proj, self.k_proj, self.v_proj))
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q = frozen_rms_norm(
        q.view(shape),
        self.q_norm.weight,
        self.q_norm.variance_epsilon,
        rotary=position_embeddings,
    )
    k = frozen_rms_norm(
        k.view(shape),
        self.k_norm.weight,
        self.k_norm.variance_epsilon,
        rotary=position_embeddings,
    )
    attend = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    out, weights = attend(
        self,
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.view(shape).transpose(1, 2),
        attention_mask,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        dropout=self.attention_dropout if self.training else 0.0,
        **kwargs,
    )
    return self.o_proj(out.flatten(-2)), weights


def _mlp(self: Qwen3MLP, x: Tensor, *, save_preactivation: DType) -> Tensor:
    from loom.layers.gated_mlp import gated_mlp

    return gated_mlp(
        x,
        self.gate_proj,
        self.up_proj,
        self.down_proj,
        save_preactivation=save_preactivation,
    )


def _install(module: nn.Module, implementation: Callable[..., Any] | None) -> None:
    if implementation is not None:
        if not hasattr(module, "_loom_original_forward"):
            setattr(module, "_loom_original_forward", module.forward)
        module.forward = MethodType(implementation, module)
    elif hasattr(module, "_loom_original_forward"):
        module.forward = getattr(module, "_loom_original_forward")
        del module._loom_original_forward


def configure_dense(
    backbone: Backbone, *, enabled: bool, save_preactivation: DType | None
) -> None:
    norm = backbone.norm.weight
    accelerated = norm.is_cuda and norm.dtype == torch.bfloat16
    if enabled and (
        not accelerated
        or any(
            m.weight.requires_grad
            for m in backbone.modules()
            if isinstance(m, Qwen3RMSNorm)
        )
    ):
        raise ValueError(
            "Fused Qwen3 attention requires CUDA BF16 with frozen RMSNorm gains"
        )
    mlp = (
        partial(_mlp, save_preactivation=save_preactivation)
        if accelerated
        and save_preactivation is not None
        and backbone.config.hidden_act == "silu"
        else None
    )
    _install(backbone.norm, _norm if enabled else None)
    for layer in backbone.layers:
        _install(layer.input_layernorm, _norm if enabled else None)
        _install(layer.post_attention_layernorm, _norm if enabled else None)
        _install(layer.self_attn, _attention if enabled else None)
        _install(layer.mlp, mlp)
