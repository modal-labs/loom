"""Instance-local compiled RMSNorm and rotary embedding for GPT-OSS LoRA training."""

from __future__ import annotations

from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from transformers.models.gpt_oss.modeling_gpt_oss import (
    ALL_ATTENTION_FUNCTIONS,
    GptOssAttention,
    GptOssRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from loom.layers.linear import normalized_input, project_attention_qkv

if TYPE_CHECKING:
    from transformers import Cache

    from .model import Backbone

_compiled_rms = torch.compile(
    GptOssRMSNorm.forward,
    fullgraph=True,
    dynamic=True,
    options={"emulate_precision_casts": True},
)


def _rms(self: GptOssRMSNorm, hidden_states: Tensor) -> Tensor:
    return normalized_input(hidden_states, partial(_compiled_rms, self))


def _attention(
    self: GptOssAttention,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None = None,
    past_key_values: Cache | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    if past_key_values is not None:
        return getattr(self, "_loom_original_forward")(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )
    # Rotate contiguous [batch, sequence, heads, head_dim] projection outputs.
    # The HF backend expects views in [batch, heads, sequence, head_dim] order.
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    name = self.config._attn_implementation
    projections = (self.q_proj, self.k_proj, self.v_proj)
    projected = (
        project_attention_qkv(hidden_states, projections)
        if name == "loom_cp"
        else (projection(hidden_states) for projection in projections)
    )
    q, k, v = (tensor.view(shape) for tensor in projected)
    cos, sin = position_embeddings
    if (
        self.head_dim == 64
        and q.size(-2) + k.size(-2) <= 256
        and q.dtype == torch.bfloat16
        and cos.shape == (*q.shape[:2], 32)
        and torch.cuda.get_device_capability(q.device)[0] >= 9
    ):
        from loom.kernels.attention.rotary import rotary

        q, k = rotary(q, k, cos, sin)
    else:
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    attend = ALL_ATTENTION_FUNCTIONS.get_interface(name, eager_attention_forward)
    out, weights = attend(
        self,
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attention_mask,
        scaling=self.scaling,
        s_aux=self.sinks,
        sliding_window=self.sliding_window,
        dropout=self.attention_dropout if self.training else 0.0,
        **kwargs,
    )
    return self.o_proj(out.reshape(*hidden_states.shape[:-1], -1).contiguous()), weights


def configure_dense(backbone: Backbone, enabled: bool) -> None:
    norms = [backbone.norm]
    attention = []
    for layer in backbone.layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
        attention.append(layer.self_attn)
    if enabled and (
        backbone.norm.weight.device.type != "cuda"
        or backbone.norm.weight.dtype != torch.bfloat16
        or any(n.weight.requires_grad for n in norms)
        or any(a.q_proj.weight.requires_grad for a in attention)
    ):
        raise ValueError(
            "fused GPT-OSS dense operations require CUDA BF16 with frozen-base LoRA"
        )
    for modules, implementation in ((norms, _rms), (attention, _attention)):
        for module in modules:
            if enabled and not hasattr(module, "_loom_original_forward"):
                setattr(module, "_loom_original_forward", module.forward)
                module.forward = MethodType(implementation, module)
            elif not enabled and hasattr(module, "_loom_original_forward"):
                module.forward = getattr(module, "_loom_original_forward")
                del module._loom_original_forward
