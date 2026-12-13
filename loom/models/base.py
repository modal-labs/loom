"""Shared model forward pass and expert routing diagnostics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from ..layers.adapter_routing import AdapterRouting, use_adapter_routing

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.layers.linear import LoRALinear
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard


class Model(nn.Module, ABC):
    vocab_size: int
    max_seq_len: int
    lm_head: nn.Linear | LoRALinear
    base_model_name_or_path: str
    base_model_revision: str
    lora_adapters: tuple[LoRAConfig | None, ...] = ()
    max_lora_rank: int | None = None
    num_adapters = 0
    pad_token_id = 0
    ddp_find_unused_parameters = False
    # Bound vocabulary workspace on long context shards.
    cp_head_chunk_size = 4096
    supports_chunked_sft = True
    lora_targets: tuple[str, ...] = ()

    @abstractmethod
    def flop_count(self, batch: FlopBatch) -> FlopCount:
        """Count logical model work for the specified documents and training targets."""

    @abstractmethod
    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        """Return the hidden states consumed by the output head."""

    def forward(
        self,
        input_ids: Tensor,
        *,
        head_chunk_size: int = 0,
        adapter_slots: Tensor | None = None,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        target_ids: Tensor | None = None,
        loss_scale: float | None = None,
        target_mask: Tensor | None = None,
    ) -> Tensor:
        if context_parallel is not None and packed is not None:
            raise ValueError("pass global packed offsets in context_parallel.packed")
        if not head_chunk_size and any(
            arg is not None for arg in (target_ids, loss_scale, target_mask)
        ):
            raise ValueError(
                "target_ids and SFT loss arguments require a chunked output head"
            )
        context = nullcontext()
        if adapter_slots is not None:
            if self.num_adapters < 1:
                raise ValueError("adapter_slots require a model with LoRA adapters")
            routing = AdapterRouting.from_tokens(
                adapter_slots, input_ids, self.num_adapters
            )
            for slot, _, _ in routing.spans:
                if self.lora_adapters and self.lora_adapters[slot] is None:
                    raise ValueError(f"LoRA adapter slot {slot} is unloaded")
            context = use_adapter_routing(routing)
        elif self.lora_adapters and self.lora_adapters[0] is None:
            raise ValueError("LoRA adapter slot 0 is unloaded")
        with context:
            hidden = self.forward_hidden(
                input_ids, packed=packed, context_parallel=context_parallel
            )
            if head_chunk_size:
                from ..layers.head import chunked_target_logprobs

                return chunked_target_logprobs(
                    hidden,
                    self.lm_head,
                    input_ids,
                    head_chunk_size,
                    target_ids=target_ids,
                    loss_scale=loss_scale,
                    target_mask=target_mask,
                )
            return self.lm_head(hidden)


@torch.no_grad()
def _count_expert_rows(
    model: Model,
    input_ids: Tensor,
    routers: Sequence[nn.Module],
    num_experts: int,
    *,
    indices_slot: int,
    packed: PackedDocuments | None = None,
    context_parallel: ContextShard | None = None,
) -> Tensor:
    """Count routed rows (including padding) by layer and expert in a separate pass."""
    counts = []

    def count(
        router: nn.Module, args: tuple[Tensor, ...], output: tuple[Tensor, ...]
    ) -> None:
        indices = output[indices_slot]
        counts.append(torch.bincount(indices.flatten(), minlength=num_experts))

    if not routers:
        raise ValueError("Expert row counts require a routed model")
    with ExitStack() as cleanup:
        for router in routers:
            cleanup.enter_context(router.register_forward_hook(count))
        model.forward_hidden(
            input_ids, packed=packed, context_parallel=context_parallel
        )
    return torch.stack(counts)
