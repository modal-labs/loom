"""Hugging Face model initialization and context-parallel attention."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from loom.train import ActivationCheckpointing

from .base import Model

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from loom.engine import PackedDocuments
    from loom.layers.linear import LoRALinear
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard


def can_fuse_dense(backbone: PreTrainedModel, weights: Iterable[Tensor]) -> bool:
    """Respect alternative attention implementations and trainable base weights."""
    return (
        backbone.config._attn_implementation == "loom_fa4"
        and not backbone.config.attention_dropout
        and all(
            w.is_cuda and w.dtype == torch.bfloat16 and not w.requires_grad
            for w in weights
        )
    )


def transformers_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    *,
    scaling: float,
    dropout: float = 0.0,
    s_aux: Tensor | None = None,
    sliding_window: int | None = None,
    loom_context_parallel: ContextShard | None = None,
    loom_packed_documents: PackedDocuments | None = None,
    **kwargs: object,
) -> tuple[Tensor, None]:
    """Transformers computes projections and RoPE on the token owners before CP."""
    from ..kernels.attention.cp_attention import context_parallel_attention

    if attention_mask is not None or dropout or not module.is_causal:
        raise ValueError("Loom attention requires causal training with zero dropout")
    out = context_parallel_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        group=loom_context_parallel.group if loom_context_parallel else None,
        packed=loom_context_parallel.packed
        if loom_context_parallel
        else loom_packed_documents,
        scaling=scaling,
        sliding_window=sliding_window,
        sinks=s_aux,
    )
    return out, None


def random_hf_model(
    config: PretrainedConfig, device: torch.device | str, dtype: torch.dtype
) -> PreTrainedModel:
    from transformers import AutoModelForCausalLM

    # Initialize weights directly on the target device in the requested dtype.
    with torch.device(device):
        return AutoModelForCausalLM.from_config(config, dtype=dtype)


class TransformersDecoder(Model):
    """HF text decoders with causal attention and canonical model/lm_head keys."""

    lm_head: nn.Linear | LoRALinear
    cp_attention_strategy = "all-gather"

    def __init__(self, hf_model: nn.Module) -> None:
        from transformers import AttentionInterface

        super().__init__()
        self.transformers_version = version("transformers")
        # Register both children under their original checkpoint names.
        self.model = getattr(hf_model, "model")
        self.lm_head = getattr(hf_model, "lm_head")
        # FA4 handles causal windows and document boundaries. Leave HF's
        # mask registry empty for this implementation.
        AttentionInterface.register("loom_fa4", transformers_attention)
        self.backbone.set_attn_implementation("loom_fa4")
        config = self.model.config
        self.pad_token_id = config.pad_token_id or 0
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings

    @property
    def backbone(self) -> PreTrainedModel:
        return self.model

    def decoder_layers(self) -> Sequence[nn.Module]:
        return getattr(self.backbone, "layers")

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        if images is not None:
            raise ValueError(f"{type(self).__name__} does not support image features")
        kwargs: dict[str, Any] = {}
        if context_parallel is not None:
            kwargs["loom_context_parallel"] = context_parallel
            kwargs["position_ids"] = context_parallel.position_ids
        elif packed is not None:
            kwargs["position_ids"] = packed.position_ids
            kwargs["loom_packed_documents"] = packed
        return self.backbone(
            input_ids=input_ids, use_cache=False, **kwargs
        ).last_hidden_state

    def set_layer_checkpointing(self, policy: ActivationCheckpointing | None) -> None:
        if policy is None or not policy.whole_layer:
            if self.backbone.is_gradient_checkpointing:
                self.backbone.gradient_checkpointing_disable()
            return
        # Non-reentrant checkpointing supports frozen inputs and trainable adapters.
        from loom.layers.adapter_routing import checkpoint_adapter_context

        kwargs: dict[str, object] = {
            "use_reentrant": False,
            "context_fn": checkpoint_adapter_context,
        }
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs,
            offload=policy is ActivationCheckpointing.LAYER_OFFLOAD,
        )
