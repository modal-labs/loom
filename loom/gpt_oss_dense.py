"""Instance-local compiled RMSNorm and rotary embedding for GPT-OSS LoRA training."""

from types import MethodType

import torch
from transformers.models.gpt_oss.modeling_gpt_oss import (
    ALL_ATTENTION_FUNCTIONS,
    GptOssRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from .layers import LoRALinear


_OPTIONS = {
    "fullgraph": True,
    "dynamic": True,
    "options": {"emulate_precision_casts": True},
}
_rms = torch.compile(GptOssRMSNorm.forward, **_OPTIONS)
_rotary = torch.compile(apply_rotary_pos_emb, **_OPTIONS)


def _attention(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_values=None,
    cache_position=None,
    **kwargs,
):
    if past_key_values is not None or "past_key_value" in kwargs:
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        return self._loom_original_forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            cache_position=cache_position,
            **kwargs,
        )
    # Rotate contiguous [batch, sequence, heads, head_dim] projection outputs.
    # The HF backend expects views in [batch, heads, sequence, head_dim] order.
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q, k = _rotary(
        self.q_proj(hidden_states).view(shape),
        self.k_proj(hidden_states).view(shape),
        *position_embeddings,
        unsqueeze_dim=2,
    )
    v = self.v_proj(hidden_states).view(shape)
    name = self.config._attn_implementation
    attend = (
        eager_attention_forward if name == "eager" else ALL_ATTENTION_FUNCTIONS[name]
    )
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


def configure_dense(backbone, enabled):
    norms = [backbone.norm]
    attention = []
    for layer in backbone.layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
        attention.append(layer.self_attn)
    if enabled and (
        backbone.norm.weight.device.type != "cuda"
        or backbone.norm.weight.dtype != torch.bfloat16
        or any(n.weight.requires_grad for n in norms)
        or any(not isinstance(a.q_proj, LoRALinear) for a in attention)
    ):
        raise ValueError(
            "fused GPT-OSS dense operations require CUDA BF16 with frozen-base LoRA"
        )
    for modules, implementation in ((norms, _rms), (attention, _attention)):
        for module in modules:
            if enabled and not hasattr(module, "_loom_original_forward"):
                module._loom_original_forward = module.forward
                module.forward = MethodType(implementation, module)
            elif not enabled and hasattr(module, "_loom_original_forward"):
                module.forward = module._loom_original_forward
                del module._loom_original_forward
