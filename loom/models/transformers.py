"""Hugging Face model initialization and context-parallel attention."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from loom.engine import PackedDocuments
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
