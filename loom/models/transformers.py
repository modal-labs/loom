"""Shared wrapper and initialization for optional Hugging Face causal language models."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version
from types import ModuleType
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .base import BenchmarkLM

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loom.engine import PackedDocuments
    from loom.flops import FlopCount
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
    loom_attention_backend: str = "auto",
    **kwargs: object,
) -> tuple[Tensor, None]:
    """Transformers computes projections and RoPE on the token owners before CP."""
    from ..kernels.cp_attention import context_parallel_attention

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
        backend=loom_attention_backend,
    )
    return out, None


def transformers_library() -> ModuleType:
    import transformers

    return transformers


def random_causal_lm(
    config: PretrainedConfig, device: torch.device | str, dtype: torch.dtype
) -> nn.Module:
    # Initialize weights directly on the target device in the requested dtype.
    with torch.device(device):
        return transformers_library().AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="eager"
        )


class TransformersLM(BenchmarkLM):
    supports_context_parallel = True
    supports_zigzag_cp = True
    cp_attention_strategy = "all-gather"
    cp_attention_backend: str | None = None

    def __init__(self, causal_lm: nn.Module) -> None:
        super().__init__()
        self.transformers_version = version("transformers")
        self.pad_token_id = causal_lm.config.pad_token_id or 0
        self.model = causal_lm.model
        self.lm_head = causal_lm.lm_head
        self.vocab_size = causal_lm.config.vocab_size
        self.max_seq_len = causal_lm.config.max_position_embeddings

    @property
    def backbone(self) -> nn.Module:
        return self.model

    def configure_context_parallel(self, backend: str = "auto") -> None:
        from transformers import AttentionInterface

        if backend not in {"auto", "torch", "fa4"}:
            raise ValueError("CP attention backend must be auto, torch or fa4")
        # No Transformers mask function is registered for this backend. Padding,
        # packed document boundaries and causal windows are handled in the kernel.
        AttentionInterface.register("loom_cp", _cp_attention)
        self.backbone.set_attn_implementation("loom_cp")
        self.cp_attention_backend = backend

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        if self.cp_attention_backend is not None:
            positions = (
                context_parallel.position_ids
                if context_parallel
                else (packed.position_ids if packed is not None else None)
            )
            return self.backbone(
                input_ids=input_ids,
                use_cache=False,
                position_ids=positions,
                loom_context_parallel=context_parallel,
                loom_packed_documents=packed,
                loom_attention_backend=self.cp_attention_backend,
            ).last_hidden_state
        if context_parallel is not None:
            raise ValueError(
                "configure_context_parallel() before passing a context shard"
            )
        if packed is not None:
            raise ValueError("packed documents require GPT-OSS varlen FA4 attention")
        return self.backbone(input_ids=input_ids, use_cache=False).last_hidden_state

    def estimate_flops(self, sequence_lengths: Sequence[int]) -> FlopCount:
        from ..flops import transformers_model_flops

        return transformers_model_flops(self, sequence_lengths)
