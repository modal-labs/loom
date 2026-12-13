"""Hugging Face model initialization and context-parallel attention."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ..kernels.attention import AttentionBackend
from .base import Model

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from loom.engine import PackedDocuments
    from loom.layers.linear import LoRALinear
    from loom.parallelism import ContextShard


def _cp_attention(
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
        raise ValueError("Loom CP attention requires causal training with zero dropout")
    out = context_parallel_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        group=loom_context_parallel.group if loom_context_parallel else None,
        sequence_layout=loom_context_parallel.sequence_layout
        if loom_context_parallel
        else "contiguous",
        sequence_lengths=loom_context_parallel.sequence_lengths
        if loom_context_parallel
        else None,
        packed=loom_context_parallel.packed
        if loom_context_parallel
        else loom_packed_documents,
        scaling=scaling,
        sliding_window=sliding_window,
        sinks=s_aux,
    )
    return out, None


def register_cp_attention() -> str:
    from transformers import AttentionInterface

    # The kernel handles padding, document boundaries and causal windows.
    # No Transformers mask function is needed for this backend.
    name = "loom_cp"
    AttentionInterface.register(name, _cp_attention)
    return name


def random_hf_model(
    config: PretrainedConfig, device: torch.device | str, dtype: torch.dtype
) -> PreTrainedModel:
    from transformers import AutoModelForCausalLM

    # Initialize weights directly on the target device in the requested dtype.
    with torch.device(device):
        return AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="eager"
        )


class TransformersDecoder(Model):
    """HF text decoders with causal attention and canonical model/lm_head keys."""

    lm_head: nn.Linear | LoRALinear
    supports_context_parallel = True
    supports_zigzag_cp = True
    cp_attention_strategy = "all-gather"
    cp_attention_backend: AttentionBackend | None = None

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.transformers_version = version("transformers")
        # Register both children under their original checkpoint names.
        self.model = getattr(hf_model, "model")
        self.lm_head = getattr(hf_model, "lm_head")
        config = self.model.config
        self.pad_token_id = config.pad_token_id or 0
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings

    @property
    def backbone(self) -> PreTrainedModel:
        return self.model

    def decoder_layers(self) -> Sequence[nn.Module]:
        return getattr(self.backbone, "layers")

    def configure_context_parallel(
        self, backend: AttentionBackend = AttentionBackend.FA4
    ) -> None:
        if backend != AttentionBackend.FA4:
            raise ValueError("Loom context parallelism requires FA4")
        self.backbone.set_attn_implementation(register_cp_attention())
        self.cp_attention_backend = AttentionBackend.FA4

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        kwargs: dict[str, Any] = {}
        if context_parallel is not None:
            if self.cp_attention_backend is None:
                raise ValueError(
                    "configure_context_parallel() before passing a context shard"
                )
            kwargs["loom_context_parallel"] = context_parallel
            kwargs["position_ids"] = context_parallel.position_ids
        elif packed is not None:
            kwargs["position_ids"] = packed.position_ids
            kwargs["loom_packed_documents"] = packed
            if self.cp_attention_backend is None:
                if self.backbone.config._attn_implementation != "loom_fa4":
                    raise ValueError("packed documents require varlen FA4 attention")
                # FA4 derives the document and window masks from the varlen offsets.
                kwargs["attention_mask"] = {
                    "full_attention": None,
                    "sliding_attention": None,
                }
        return self.backbone(
            input_ids=input_ids, use_cache=False, **kwargs
        ).last_hidden_state

    def set_layer_checkpointing(self, enabled: bool) -> None:
        if not enabled:
            if self.backbone.is_gradient_checkpointing:
                self.backbone.gradient_checkpointing_disable()
            return
        # Non-reentrant checkpointing supports frozen inputs and trainable adapters.
        kwargs: dict[str, object] = {"use_reentrant": False}
        if self.num_adapters > 1:
            from loom.layers.adapter_routing import checkpoint_adapter_context

            kwargs["context_fn"] = checkpoint_adapter_context
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )
