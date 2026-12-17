"""Shared model forward pass and expert routing diagnostics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.utils.checkpoint import checkpoint

from ..hardware import training_gpu_family
from ..layers.adapter_routing import (
    AdapterRouting,
    ExpertBatch,
    checkpoint_adapter_context,
    current_adapter_routing,
    use_adapter_routing,
    use_expert_batch,
)
from ..layers.head import chunked_target_logprobs, finalize_logits
from ..numerics import DType
from ..train import ActivationCheckpointing

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.linear import LoRALinear
    from loom.layers.lora_config import LoRAConfig
    from loom.layers.moe_graphs import MoEGraphs
    from loom.models.vision import ImageTower, VisionCheckpoint
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard, ExpertParallel
    from loom.train import TrainingConfig


def run_layer(
    policy: ActivationCheckpointing | None,
    layer: nn.Module,
    hidden: Tensor,
    *args: object,
    keep_input: bool = False,
) -> Any:
    """Replay a decoder layer in backward, optionally offloading its input."""
    if (
        torch.is_grad_enabled()
        and not hidden.requires_grad
        and isinstance(layer, FSDPModule)
        and current_adapter_routing() is not None
    ):
        # One FSDP peer may have only head adapters in this document.
        # Its frozen decoder must still join its peers' backward gathers.
        hidden = hidden.detach().requires_grad_()
    if not (
        policy and policy.whole_layer and layer.training and torch.is_grad_enabled()
    ):
        return layer(hidden, *args)

    # The outer hook sees direct tensor inputs. Non-reentrant checkpointing
    # handles intermediate saves itself. Shared residual blocks stay resident.
    offload = (
        policy is ActivationCheckpointing.LAYER_OFFLOAD
        and hidden.is_cuda
        and not keep_input
    )
    with (
        torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
    ):
        return checkpoint(
            layer,
            hidden,
            *args,
            use_reentrant=False,
            context_fn=checkpoint_adapter_context,
        )


@dataclass(frozen=True)
class ModelPreset:
    """Checkpoint identity and capabilities needed before loading its weights."""

    checkpoint: str
    revision: str
    tokenizer_subfolder: ClassVar[str] = ""
    custom_tokenizer: ClassVar[bool] = False
    has_experts: ClassVar[bool] = False
    supports_mlp_lora: ClassVar[bool] = True
    lora_expert_weights: ClassVar[DType | None] = None

    @property
    def supports_full_finetuning(self) -> bool:
        return False

    @property
    def tokenizer_source(self) -> tuple[str, str]:
        return self.checkpoint, self.revision

    def load_vision(
        self, checkpoint: VisionCheckpoint, device: torch.device
    ) -> ImageTower | None:
        """Load the frozen image tower, or return None for text-only presets."""
        return None


class Model(nn.Module, ABC):
    vocab_size: int
    max_seq_len: int
    if TYPE_CHECKING:

        @property
        def lm_head(self) -> nn.Linear | LoRALinear: ...

    _moe_graphs: MoEGraphs | None = None
    _expert_lora_capacity = 0
    rounding_rng: SeedGenerator | None = None
    mxfp8_training = False
    expert_parallel: ExpertParallel | None = None
    logit_softcap: float | None = None
    base_model_name_or_path: str
    base_model_revision: str
    lora_adapters: tuple[LoRAConfig | None, ...] = ()
    max_lora_rank: int | None = None
    num_adapters = 0
    document_lora = False
    pad_token_id = 0
    # Bound vocabulary workspace on long context shards.
    cp_head_chunk_size = 4096
    supports_chunked_sft = True
    lora_targets: tuple[str, ...] = ()

    def full_finetuning_exclusions(self) -> set[nn.Parameter]:
        """Checkpoint parameters outside the differentiable language model."""
        return set()

    def precision_metrics(
        self, config: TrainingConfig, *, pretrained: bool
    ) -> dict[str, object]:
        """Report effective arithmetic after the model has selected its kernels."""
        experts = self.expert_precision(pretrained=pretrained)
        if experts is None:
            return {}
        if "resident_dtype" not in experts:
            return {"expert_precision": experts}
        return {
            "expert_precision": experts,
            "expert_compute": experts["forward_arithmetic"],
            "expert_weights": experts["resident_dtype"],
            "expert_grad_rounding": config.expert_grad_rounding
            if experts["input_gradient_arithmetic"] == DType.MXFP8
            else None,
        }

    def expert_precision(self, pretrained: bool) -> dict[str, object] | None:
        return None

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
        images: ImageBatch | None = None,
    ) -> Tensor:
        """Return the hidden states consumed by the output head."""

    def forward(
        self,
        input_ids: Tensor,
        *,
        head_chunk_size: int = 0,
        images: ImageBatch | None = None,
        adapter_slots: Tensor | AdapterRouting | None = None,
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
        # Keep a single plain document on the same variable-length attention
        # and scan paths it takes when packed with other adapters.
        if (
            self.document_lora
            and input_ids.is_cuda
            and input_ids.size(0) == 1
            and packed is None
        ):
            from loom.engine import PackedDocuments

            if context_parallel is None:
                width = input_ids.size(1)
                packed = PackedDocuments(
                    (width,), torch.arange(width, device=input_ids.device)[None]
                )
            elif context_parallel.packed is None:
                context_parallel = replace(
                    context_parallel,
                    packed=PackedDocuments.from_lengths(
                        (context_parallel.global_length,), input_ids.device
                    ),
                )
        context = nullcontext()
        routing = None
        if adapter_slots is not None:
            if self.num_adapters < 1:
                raise ValueError("adapter_slots require a model with LoRA adapters")
            routing = (
                adapter_slots
                if isinstance(adapter_slots, AdapterRouting)
                else AdapterRouting.from_tokens(
                    adapter_slots, input_ids, self.num_adapters
                )
            )
            for slot, _, _ in routing.spans:
                if self.lora_adapters and self.lora_adapters[slot] is None:
                    raise ValueError(f"LoRA adapter slot {slot} is unloaded")
            context = use_adapter_routing(routing)
        elif self.lora_adapters and self.lora_adapters[0] is None:
            raise ValueError("LoRA adapter slot 0 is unloaded")
        elif self.document_lora:
            # A direct model call with the implicit slot should use the
            # same projection path as an explicit slot zero.
            rows = input_ids.numel()
            routing = AdapterRouting(input_ids.new_zeros(rows), ((0, 0, rows),))
            context = use_adapter_routing(routing)
        with context, ExitStack() as stack:
            graphs = self._moe_graphs
            variable = (
                (self.num_adapters > 1 or self.max_lora_rank is not None)
                and self._expert_lora_capacity > 0
                and training_gpu_family(input_ids.device) is not None
            )
            batch = None
            if routing is not None and routing.experts is not None:
                # The document schedule already contains each EP source's
                # token count and active adapters. No second exchange needed.
                sources = routing.experts.sources
                group = (
                    self.expert_parallel.group
                    if self.expert_parallel is not None
                    else None
                )
                batch = ExpertBatch(
                    group,
                    max(sum(n for _, n in docs) for docs in sources),
                    tuple(sorted({s for docs in sources for s, _ in docs})),
                    reserved_rank=self._expert_lora_capacity,
                )
            elif self.expert_parallel is not None:
                group = self.expert_parallel.group
                same_pack = (
                    context_parallel is not None
                    and context_parallel.group.size() % group.size() == 0
                )
                batch = ExpertBatch.prepare(
                    group,
                    input_ids,
                    input_ids.numel(),
                    num_adapters=self.num_adapters,
                    same_pack=same_pack,
                    exact=graphs is not None and graphs.active and graphs.exact,
                )
            elif variable or (graphs is not None and graphs.active):
                active = (
                    tuple(slot for slot, _, _ in routing.spans) if routing else (0,)
                )
                batch = ExpertBatch(None, input_ids.numel(), active)
            if batch is not None:
                if variable:
                    batch = replace(batch, reserved_rank=self._expert_lora_capacity)
                stack.enter_context(
                    use_expert_batch(
                        graphs.bind(batch) if graphs is not None else batch
                    )
                )
            hidden = self.forward_hidden(
                input_ids,
                packed=packed,
                context_parallel=context_parallel,
                images=images,
            )
            if head_chunk_size:
                return chunked_target_logprobs(
                    hidden,
                    self.lm_head,
                    input_ids,
                    head_chunk_size,
                    target_ids=target_ids,
                    loss_scale=loss_scale,
                    target_mask=target_mask,
                    softcap=self.logit_softcap,
                    vocab_size=self.vocab_size,
                )
            return finalize_logits(
                self.lm_head(hidden), self.vocab_size, self.logit_softcap
            )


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
