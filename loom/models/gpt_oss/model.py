"""GPT-OSS presets, training backends and expert routing diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, Self

import torch
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.hardware import require_training_gpu
from loom.layers.linear import linear_flops, replay_lora_inputs
from loom.layers.moe import gated_moe_flops
from loom.layers.transformer import attention_flops
from loom.numerics import DType
from loom.train import ActivationCheckpointing

from ..base import Model, _count_expert_rows
from ..transformers import random_hf_model, register_cp_attention

if TYPE_CHECKING:
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssDecoderLayer,
        GptOssModel,
    )

    from loom.engine import PackedDocuments
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard, ExpertParallel, Parallelism
    from loom.train import TrainingConfig

    from .experts import DenseExperts
    from .packed import PackedExperts

    # nn.ModuleList erases the element type of Hugging Face's decoder stack.
    class Backbone(GptOssModel):
        layers: Sequence[GptOssDecoderLayer]


def gpt_oss_config(name: str) -> GptOssConfig:
    from transformers import GptOssConfig

    from .checkpoint import PRESETS

    if (preset := PRESETS.get(name)) is None:
        raise ValueError(f"Unknown GPT-OSS model {name!r}")
    # Both releases share the same attention, expert widths and YaRN settings.
    return GptOssConfig(
        num_hidden_layers=preset.num_hidden_layers,
        num_local_experts=preset.num_local_experts,
        num_experts_per_tok=4,
        router_aux_loss_coef=0.9,
        hidden_size=2880,
        intermediate_size=2880,
        vocab_size=201088,
        head_dim=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        pad_token_id=199999,
        eos_token_id=200002,
        use_cache=False,
    )


class GptOss(Model):
    supports_context_parallel = True
    supports_zigzag_cp = True
    cp_attention_strategy = "all-gather"
    cp_attention_backend: Literal["fa4"] | None = None
    loom_fuse_dense = False
    expert_parallel: ExpertParallel | None = None
    ep_backend: str | None = None
    peer_tokens_per_rank = 0
    rounding_rng: SeedGenerator | None = None
    lora_attention_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    # GPT-OSS stores all expert weights in two stacked parameters. Its adapter
    # installer attaches the shared-outer factors directly to the expert bank.
    lora_mlp_targets: tuple[str, ...] = ()

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.transformers_version = version("transformers")
        # Register both children under their original checkpoint names.
        self.model: Backbone = getattr(hf_model, "model")
        self.lm_head = getattr(hf_model, "lm_head")
        config = self.model.config
        self.pad_token_id = config.pad_token_id or 0
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings

    @property
    def backbone(self) -> Backbone:
        return self.model

    def decoder_layers(self) -> Sequence[GptOssDecoderLayer]:
        return self.backbone.layers

    def expert_banks(self) -> tuple[DenseExperts | PackedExperts, ...]:
        return tuple(layer.mlp.experts for layer in self.decoder_layers())

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        from loom.layers.linear import attach_configured_lora

        from .experts import attach_expert_lora

        attach_configured_lora(self, configs, expert_bank=True)
        ranks = tuple(c.rank if c.train_mlp else 0 for c in configs)
        if any(ranks):
            for bank in self.expert_banks():
                attach_expert_lora(
                    bank, max(ranks), num_adapters=len(ranks), slot_ranks=ranks
                )
            self.lora_targets += (
                "experts.gate_proj",
                "experts.up_proj",
                "experts.down_proj",
            )

    def validate_adapter_snapshot(self, experts: set[str], dense: set[str]) -> None:
        layers = range(len(self.decoder_layers()))
        if experts != {f"model.layers.{i}.mlp.experts.expert_lora" for i in layers}:
            raise ValueError(
                "Broad GPT-OSS snapshots require expert adapters in every layer"
            )

        attention = dense - {"lm_head"}
        if attention and attention != {
            f"model.layers.{i}.self_attn.{target}"
            for i in layers
            for target in self.lora_attention_targets
        }:
            raise ValueError("Attention LoRA requires all Q/K/V/O projections")

    def configure_training(self, config: TrainingConfig) -> None:
        from .packed import PackedExperts

        weight = self.backbone.embed_tokens.weight
        accelerated = weight.is_cuda and weight.dtype == torch.bfloat16
        attention = config.attention
        if attention == "auto":
            attention = "fa4" if accelerated or config.parallelism.cp > 1 else "eager"
        experts = config.experts
        # Peer routing selects the family-specific expert kernel in the MoE plan.
        if (
            experts == "auto"
            and config.ep_backend != "peer"
            and config.expert_compute == DType.BF16
        ):
            if not accelerated:
                experts = "eager"
            elif require_training_gpu(weight.device) == "blackwell":
                experts = "cute"
            elif isinstance(self.expert_banks()[0], PackedExperts):
                experts = "fused"
            else:
                experts = "grouped"
        configure_gpt_oss_training(
            self,
            attention=attention,
            experts=experts,
            expert_compute=config.expert_compute,
            expert_grad_rounding=config.expert_grad_rounding,
            activation_checkpointing=config.activation_checkpointing,
            fuse_dense=config.fuse_dense,
        )

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        if self.rounding_rng is not None:
            # All layers and TrainingState share this cursor, even across backend switches.
            device = self.backbone.embed_tokens.weight.device
            if device.type != "meta":
                self.rounding_rng.to(device)
        return self

    def configure_context_parallel(self, backend: Literal["fa4"] = "fa4") -> None:
        if backend != "fa4":
            raise ValueError("Loom context parallelism requires FA4")
        self.backbone.set_attn_implementation(register_cp_attention())
        self.cp_attention_backend = backend

    def configure_expert_parallel(
        self,
        ep: ExpertParallel,
        *,
        backend: str,
        tokens_per_rank: int | None = None,
    ) -> None:
        """Give each owner a contiguous interval of checkpoint experts."""
        from .experts import routed_forward, shard_experts

        if self.expert_parallel is not None:
            raise ValueError("GPT-OSS expert parallelism is already configured")
        if backend not in {"torch", "peer"}:
            raise ValueError("GPT-OSS expert parallelism requires torch or peer")
        if backend != "torch":
            bank = self.backbone.layers[0].mlp.experts
            if getattr(bank.forward, "__func__", None) is not routed_forward:
                raise ValueError("peer EP requires the auto or cute expert backend")
            if tokens_per_rank is not None and tokens_per_rank < 1:
                raise ValueError("peer EP needs a positive token capacity per rank")
        shard_experts(self.backbone, ep.group)
        self.expert_parallel = ep
        self.ep_backend = backend
        if backend != "torch" and tokens_per_rank is not None:
            self.reserve_peer_workspace(tokens_per_rank)

    def reserve_peer_workspace(self, tokens_per_rank: int) -> None:
        """Grow collectively between microbatches, with the same bound on every peer."""
        from loom.layers.moe import MoEWorkspace

        from .experts import prepare_expert_plan

        ep = self.expert_parallel
        if ep is None or self.ep_backend == "torch" or tokens_per_rank < 1:
            raise ValueError("a positive capacity and peer EP are required")
        if tokens_per_rank <= self.peer_tokens_per_rank:
            return
        bank = self.backbone.layers[0].mlp.experts
        self.close_expert_parallel()
        adapter = getattr(bank, "expert_lora", None)
        rank = (
            max(
                (
                    adapter.adapter_for_slot(i).gate_A.size(0)
                    for i in range(adapter.num_adapters)
                ),
                default=0,
            )
            if adapter is not None
            else 0
        )
        prepare_expert_plan(
            self.backbone,
            ep.group,
            peer=MoEWorkspace(
                tokens_per_rank=tokens_per_rank,
                topk=self.backbone.config.num_experts_per_tok,
                hidden=bank.hidden_size,
                experts_per_rank=bank.num_experts,
                lora_rank=rank,
                compute=getattr(bank, "forward_dtype", DType.BF16),
                rounding_rng=getattr(bank, "grad_rng", None),
            ),
        )
        self.peer_tokens_per_rank = tokens_per_rank

    def close_expert_parallel(self) -> None:
        """Collectively release the peer workspace after all updates and tracing."""
        if self.peer_tokens_per_rank:
            self.backbone.layers[0].mlp.experts.moe_plan.close()
            for layer in self.backbone.layers:
                del layer.mlp.experts.moe_plan
            self.peer_tokens_per_rank = 0

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        from .experts import expert_shards

        return tuple(p for bank in self.expert_banks() for p in expert_shards(bank))

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        if (
            self.expert_parallel is None
            and getattr(
                self.backbone.layers[0].mlp.experts, "loaded_expert_range", None
            )
            is not None
        ):
            raise ValueError(
                "configure the expert mesh before forwarding a sharded GPT-OSS checkpoint"
            )
        if self.ep_backend == "peer" and not self.peer_tokens_per_rank:
            raise RuntimeError("reserve the peer workspace before the first forward")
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
                    raise ValueError(
                        "packed documents require GPT-OSS varlen FA4 attention"
                    )
                # FA4 derives the document and window masks from the varlen offsets.
                kwargs["attention_mask"] = {
                    "full_attention": None,
                    "sliding_attention": None,
                }
        replay = (
            getattr(self.backbone.layers[0].mlp.experts, "save_preactivation", None)
            is not None
            and torch.is_grad_enabled()
            and not self.backbone.gradient_checkpointing
        )
        with replay_lora_inputs() if replay else nullcontext():
            return self.backbone(
                input_ids=input_ids, use_cache=False, **kwargs
            ).last_hidden_state

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        """Compose logical layer costs without reading parameters or adapter slots."""
        config = self.backbone.config
        width = config.hidden_size
        count = FlopCount()
        # Frozen embeddings need no gradient. Each first adapted projection
        # starts the backward path through subsequent frozen operators.
        input_grad = batch.train_base
        for block in self.decoder_layers():
            attn = attention_flops(
                batch,
                width=width,
                heads=config.num_attention_heads,
                kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                window=block.self_attn.sliding_window,
                input_grad=input_grad,
            )
            moe = gated_moe_flops(
                batch,
                width=width,
                intermediate=config.intermediate_size,
                experts=config.num_local_experts,
                top_k=block.mlp.router.top_k,
                input_grad=bool(attn.backward),
            )
            count += attn + moe
            input_grad = bool(moe.backward)
        return count + linear_flops(
            batch,
            width,
            config.vocab_size,
            rows=batch.tokens - len(batch.lengths),
            input_grad=input_grad,
            rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
        )

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, Any]:
        from .metrics import expert_precision

        return expert_precision(self, backend, pretrained)

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        config = self.backbone.config
        routers = [layer.mlp.router for layer in self.backbone.layers]
        return _count_expert_rows(
            self,
            input_ids,
            routers,
            config.num_local_experts,
            indices_slot=-1,
            packed=packed,
            context_parallel=context_parallel,
        )


def configure_gpt_oss_training(
    model: nn.Module,
    *,
    attention: str,
    activation_checkpointing: ActivationCheckpointing
    | None = ActivationCheckpointing.PREACT_MXFP8,
    experts: str = "eager",
    expert_compute: DType = DType.BF16,
    expert_grad_rounding: str = "stochastic",
    fuse_dense: bool = False,
) -> None:
    """Select GPT-OSS attention, expert execution and decoder recomputation."""
    if not isinstance(model, GptOss) or model.backbone.config.model_type != "gpt_oss":
        raise ValueError(
            "attention and decoder checkpoint options require a GPT-OSS model"
        )
    if attention not in ("eager", "flex", "fa4"):
        raise ValueError("GPT-OSS attention must be eager, flex or fa4")
    if model.cp_attention_backend is not None and attention != "fa4":
        raise ValueError("GPT-OSS context parallelism requires FA4")
    if (
        attention != "eager"
        and model.backbone.embed_tokens.weight.device.type != "cuda"
    ):
        raise ValueError(
            f"GPT-OSS {attention} attention requires CUDA for attention sinks"
        )
    from .experts import configure_experts

    if expert_grad_rounding not in {"nearest", "stochastic"}:
        raise ValueError("expert gradient rounding must be nearest or stochastic")
    # The same policy is used by local experts and by plans rebuilt for EP
    # or a larger peer workspace. CPU reference models use ordinary autograd.
    save = activation_checkpointing.preactivation if activation_checkpointing else None
    for bank in model.expert_banks():
        bank.save_preactivation = save if bank.down_proj_bias.is_cuda else None
    expert_compute = configure_experts(model.backbone, experts, compute=expert_compute)
    rng = None
    if (
        expert_compute in (DType.MXFP4, DType.NVFP4, DType.MXFP8)
        and expert_grad_rounding == "stochastic"
    ):
        from torch import distributed as dist

        from loom.kernels.rounding_rng import SeedGenerator

        rng = getattr(model, "rounding_rng", None)
        if rng is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
            rng = SeedGenerator(
                torch.initial_seed() ^ rank, model.backbone.embed_tokens.weight.device
            )
            model.rounding_rng = rng
    for layer in model.backbone.layers:
        layer.mlp.experts.grad_rng = rng
    if model.cp_attention_backend is None:
        implementation = "flex_attention" if attention == "flex" else attention
        if attention == "fa4":
            from loom.kernels.attention.fa4 import register_fa4

            implementation = register_fa4()
        model.backbone.set_attn_implementation(implementation)
    if fuse_dense or getattr(model, "loom_fuse_dense", False):
        from .dense import configure_dense

        configure_dense(model.backbone, fuse_dense)
        model.loom_fuse_dense = fuse_dense
    if activation_checkpointing is ActivationCheckpointing.LAYER:
        # Frozen token embeddings have no gradient in LoRA runs. The non-reentrant
        # implementation still propagates gradients to adapters inside the block.
        kwargs: dict[str, object] = {"use_reentrant": False}
        if model.num_adapters > 1:
            from loom.layers.adapter_routing import checkpoint_adapter_context

            kwargs["context_fn"] = checkpoint_adapter_context
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )
    elif model.backbone.gradient_checkpointing:
        model.backbone.gradient_checkpointing_disable()


def build_gpt_oss(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
    *,
    expert_weights: str | None = None,
    parallelism: Parallelism | None = None,
) -> GptOss:
    device = torch.device(device)
    if device.type != "meta":
        require_training_gpu(device)
    config = gpt_oss_config(name)
    if weights == "pretrained":
        from .checkpoint import PRESETS, load_pretrained

        preset = PRESETS[name]
        hf_model = load_pretrained(
            preset,
            device,
            dtype,
            expert_weights=expert_weights or "bf16",
            parallelism=parallelism,
        )
        model = GptOss(hf_model)
        model.base_model_name_or_path = preset.checkpoint
        model.base_model_revision = preset.revision
        return model
    return GptOss(random_hf_model(config, device, dtype))
