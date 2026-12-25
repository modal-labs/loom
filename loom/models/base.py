"""Shared model forward pass and layer checkpointing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.utils.checkpoint import checkpoint

from ..activation_offload import layer_offload_scope, offload_layer_input
from ..layers.adapter_routing import (
    AdapterRouting,
    checkpoint_adapter_context,
    current_adapter_routing,
    use_adapter_routing,
)
from ..layers.head import _HeadLoss, chunked_target_logprobs, finalize_logits
from ..layers.linear import Linear
from ..numerics import DType
from ..parallelism import Parallelism, owned_expert_range
from ..train import DEFAULT_HEAD_CHUNK_SIZE, ActivationCheckpointing

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.flops import FlopBatch, FlopCount
    from loom.kernels.rounding import RoundingKey
    from loom.layers.linear import LoRALinear
    from loom.layers.lora_config import LoRAConfig
    from loom.models.vision import ImageTower, VisionCheckpoint
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import TrainingConfig

    from .gpt_oss.model import GptOss
    from .qwen3.model import Qwen3


def initialize_decoder(model: Qwen3 | GptOss, dtype: torch.dtype) -> None:
    config = model.backbone.config
    if config.attention_dropout:
        raise ValueError("Loom attention requires zero dropout")
    model.pad_token_id = config.pad_token_id or 0
    model.vocab_size = config.vocab_size
    model.max_seq_len = config.max_position_embeddings
    model.lm_head = Linear(
        config.hidden_size, config.vocab_size, bias=False, dtype=dtype
    )
    for module in model.modules():
        if isinstance(module, (Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=config.initializer_range)
            if isinstance(module, Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])

    model.tie_weights()


def tie_decoder_weights(model: Qwen3 | GptOss) -> None:
    if model.backbone.config.tie_word_embeddings:
        model.lm_head.weight = model.backbone.embed_tokens.weight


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

    offload = (
        policy is ActivationCheckpointing.LAYER_OFFLOAD
        and hidden.is_cuda
        and not keep_input
    )
    with offload_layer_input(hidden) if offload else nullcontext():
        return checkpoint(
            layer,
            hidden,
            *args,
            use_reentrant=False,
            context_fn=checkpoint_adapter_context,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BuildOptions:
    """Inputs shared by preset builders, before attaching any adapters."""

    device: torch.device
    dtype: torch.dtype = torch.bfloat16
    weights: str = "random"
    parallelism: Parallelism | None = None
    directory: Path | None = None
    full_finetuning: bool = False

    def expert_range(self, total: int) -> tuple[int, int] | None:
        return owned_expert_range(total, self.parallelism)


@dataclass(frozen=True)
class ModelPreset(ABC):
    """Checkpoint identity and capabilities needed before loading its weights."""

    checkpoint: str
    revision: str
    tokenizer_subfolder: ClassVar[str] = ""
    weight_index: ClassVar[str] = "model.safetensors.index.json"
    custom_tokenizer: ClassVar[bool] = False
    has_experts: ClassVar[bool] = False
    supports_mlp_lora: ClassVar[bool] = True

    @abstractmethod
    def build(self, options: BuildOptions) -> Model:
        """Construct the base decoder and load the requested weights."""

    @property
    def recurrent_chunk_size(self) -> int:
        """Local token alignment that avoids recurrent CP boundary exchanges."""
        return 1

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

    _sr_key: RoundingKey | None = None
    mxfp8_training = False
    logit_softcap: float | None = None
    logit_scale: float = 1.0
    base_model_name_or_path: str
    base_model_revision: str
    lora_adapters: tuple[LoRAConfig | None, ...] = ()
    max_lora_config: LoRAConfig | None = None
    max_lora_rank: int | None = None
    num_adapters = 0
    pad_token_id = 0
    # Bound vocabulary projection memory independently of the local sequence length.
    default_head_chunk_size = DEFAULT_HEAD_CHUNK_SIZE
    supports_chunked_sft = True
    lora_targets: tuple[str, ...] = ()

    def convert_hf_weight(self, name: str, value: Tensor) -> Tensor:
        """Swap between Loom and Transformers weight layouts on import or export."""
        return value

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

    def _forward_context(
        self,
        input_ids: Tensor,
        routing: AdapterRouting | None,
        context_parallel: ContextShard | None,
    ) -> AbstractContextManager[None]:
        return nullcontext()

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
        head_loss: _HeadLoss | None = None,
    ) -> Tensor:
        if context_parallel is not None and packed is not None:
            raise ValueError("pass global packed offsets in context_parallel.packed")
        if not head_chunk_size and (target_ids is not None or head_loss is not None):
            raise ValueError("target_ids and head_loss require a chunked output head")
        # Keep a single plain document on the same variable-length attention
        # and scan paths it takes when packed with other adapters.
        if (
            self.num_adapters
            and input_ids.is_cuda
            and input_ids.size(0) == 1
            and packed is None
            and (context_parallel is None or context_parallel.packed is None)
        ):
            from loom.engine import PackedDocuments

            if context_parallel is None:
                packed = PackedDocuments.single(input_ids.size(1), input_ids.device)
            else:
                context_parallel = replace(
                    context_parallel,
                    packed=PackedDocuments.single(
                        context_parallel.global_length, input_ids.device
                    ),
                )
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
        elif self.lora_adapters and self.lora_adapters[0] is None:
            raise ValueError("LoRA adapter slot 0 is unloaded")
        elif self.num_adapters:
            routing = AdapterRouting(
                torch.zeros_like(input_ids).flatten(), ((0, 0, input_ids.numel()),)
            )
        with ExitStack() as stack:
            if routing is not None:
                stack.enter_context(use_adapter_routing(routing))
            stack.enter_context(
                self._forward_context(input_ids, routing, context_parallel)
            )
            if self.training and torch.is_grad_enabled() and input_ids.is_cuda:
                stack.enter_context(layer_offload_scope())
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
                    head_loss=head_loss,
                    softcap=self.logit_softcap,
                    logit_scale=self.logit_scale,
                    vocab_size=self.vocab_size,
                )
            return finalize_logits(
                self.lm_head(hidden),
                self.vocab_size,
                self.logit_softcap,
                self.logit_scale,
            )
