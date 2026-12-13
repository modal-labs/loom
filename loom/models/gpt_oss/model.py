"""GPT-OSS presets, training backends and expert routing diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor, nn

from loom.hardware import require_training_gpu
from loom.layers.linear import replay_lora_inputs
from loom.numerics import DType

from ..base import _count_expert_rows
from ..transformers import TransformersLM, random_causal_lm, transformers_library

if TYPE_CHECKING:
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssDecoderLayer,
        GptOssModel,
    )

    from loom.engine import PackedDocuments
    from loom.flops import FlopCount
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.parallelism import ContextShard, ExpertParallel, Parallelism

    # nn.ModuleList erases the element type of Hugging Face's decoder stack.
    class Backbone(GptOssModel):
        layers: Sequence[GptOssDecoderLayer]
else:
    Backbone = nn.Module


def gpt_oss_config(name: str) -> GptOssConfig:
    if name != "gpt-oss-20b":
        raise ValueError(f"Unknown GPT-OSS model {name!r}")
    # In Transformers 5.19 the other dimension and RoPE defaults already
    # match openai/gpt-oss-20b. No checkpoint or remote code is fetched.
    return transformers_library().GptOssConfig(
        num_hidden_layers=24,
        num_local_experts=32,
        num_experts_per_tok=4,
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


class GptOssLM(TransformersLM[Backbone]):
    loom_fuse_dense = False
    expert_parallel: ExpertParallel | None = None
    ep_backend: str | None = None
    peer_tokens_per_rank = 0
    rounding_rng: SeedGenerator | None = None
    lora_targets = ("q_proj", "v_proj")
    lora_attention_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    # GPT-OSS stores all expert weights in two stacked parameters. Its adapter
    # installer attaches the shared-outer factors directly to the expert bank.
    lora_mlp_targets: tuple[str, ...] = ()

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        if self.rounding_rng is not None:
            # All layers and TrainingState share this cursor, even across backend switches.
            device = self.backbone.embed_tokens.weight.device
            if device.type != "meta":
                self.rounding_rng.to(device)
        return self

    def configure_expert_parallel(
        self,
        ep: ExpertParallel,
        *,
        backend: str,
        tokens_per_rank: int | None = None,
    ) -> None:
        """Give each owner a contiguous interval of checkpoint experts."""
        from .experts import cute_forward, shard_experts

        if self.expert_parallel is not None:
            raise ValueError("GPT-OSS expert parallelism is already configured")
        if backend not in {"torch", "peer", "nvfp4-peer"}:
            raise ValueError("GPT-OSS expert parallelism requires torch or peer")
        if backend != "torch":
            bank = self.backbone.layers[0].mlp.experts
            if getattr(bank.forward, "__func__", None) is not cute_forward:
                raise ValueError("peer EP requires the CuTe expert backend")
            if tokens_per_rank is not None and tokens_per_rank < 1:
                raise ValueError("peer EP needs a positive token capacity per rank")
        shard_experts(self.backbone, ep.group)
        self.expert_parallel = ep
        self.ep_backend = backend
        if backend != "torch" and tokens_per_rank is not None:
            self.reserve_peer_workspace(tokens_per_rank)

    def reserve_peer_workspace(self, tokens_per_rank: int) -> None:
        """Grow collectively between microbatches, with the same bound on every peer."""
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
                (adapter.adapter_for_slot(i).rank for i in range(adapter.num_adapters)),
                default=0,
            )
            if adapter is not None
            else 0
        )
        topk = self.backbone.config.num_experts_per_tok
        # The workspace is shared across layers. All source ranks can
        # route all their tokens to experts owned by a single rank.
        capacity = tokens_per_rank * topk * ep.group.size()
        if getattr(bank, "forward_dtype", DType.BF16) in (DType.MXFP4, DType.NVFP4):
            from loom.kernels.nvfp4_peer_moe import prepare_fp4_peer_moe

            plan = prepare_fp4_peer_moe(
                ep.group,
                bank.down_proj_bias.device,
                tokens=tokens_per_rank,
                topk=topk,
                hidden=bank.hidden_size,
                experts_per_rank=bank.num_experts,
                rank=max(8, rank + (-rank % 8)),
                capacity=capacity,
                stochastic_rounding=self.rounding_rng is not None,
                rounding_rng=self.rounding_rng,
            )
        else:
            from loom.kernels.nvlink_moe import prepare_peer_plan

            plan = prepare_peer_plan(
                ep.group,
                bank.down_proj_bias.device,
                max_rows=capacity,
                max_width=bank.hidden_size + 2 * rank,
                max_slots=tokens_per_rank * topk,
                graphable=True,
            )
            plan.trim_rows = True
        for layer in self.backbone.layers:
            layer.mlp.experts.peer_plan = plan
        self.peer_tokens_per_rank = tokens_per_rank

    def configure_moe_recompute(self, dtype: DType) -> None:
        """Retain post-LoRA gate/up and recompute the activation for down-A gradients."""
        if dtype not in (DType.BF16, DType.MXFP8):
            raise ValueError("saved gate/up preactivations require BF16 or MXFP8")
        bank = self.backbone.layers[0].mlp.experts
        plan = getattr(bank, "peer_plan", None)
        if (
            not hasattr(plan, "save_preactivation")
            or getattr(bank, "expert_lora", None) is None
        ):
            raise ValueError(
                "selective MoE recomputation requires FP4 peer EP and expert LoRA"
            )
        plan.save_preactivation = DType(dtype)

    def close_expert_parallel(self) -> None:
        """Collectively release the peer workspace after all updates and tracing."""
        plan = getattr(self.backbone.layers[0].mlp.experts, "peer_plan", None)
        if plan is not None:
            if hasattr(plan, "close"):
                plan.close()
            for layer in self.backbone.layers:
                del layer.mlp.experts.peer_plan
            self.peer_tokens_per_rank = 0

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        from .experts import expert_shards

        return tuple(
            p
            for layer in self.backbone.layers
            for p in expert_shards(layer.mlp.experts)
        )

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
        plan = getattr(self.backbone.layers[0].mlp.experts, "peer_plan", None)
        if self.ep_backend in ("peer", "nvfp4-peer") and plan is None:
            raise RuntimeError("reserve the peer workspace before the first forward")
        replay = (
            getattr(plan, "save_preactivation", None) is not None
            and torch.is_grad_enabled()
            and not self.backbone.gradient_checkpointing
        )
        with replay_lora_inputs() if replay else nullcontext():
            if packed is None or self.cp_attention_backend is not None:
                return super().forward_hidden(
                    input_ids, packed=packed, context_parallel=context_parallel
                )
            if self.backbone.config._attn_implementation != "loom_fa4":
                raise ValueError(
                    "packed documents require GPT-OSS varlen FA4 attention"
                )
            return self.backbone(
                input_ids=input_ids,
                use_cache=False,
                position_ids=packed.position_ids,
                loom_packed_documents=packed,
                # FA4 derives the document and window masks from the varlen offsets.
                attention_mask={"full_attention": None, "sliding_attention": None},
            ).last_hidden_state

    def estimate_flops(self, sequence_lengths: Sequence[int]) -> FlopCount:
        from loom.flops import gpt_oss_model_flops

        return gpt_oss_model_flops(self, sequence_lengths)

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


def attach_gpt_oss_lora(
    model: GptOssLM, rank: int, scope: str, *, num_adapters: int = 1
) -> None:
    """Freeze base weights, then install attention and optionally expert factors."""
    from loom.layers import attach_lora

    if scope == "all":
        model.lora_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    attach_lora(model, rank, num_adapters=num_adapters)
    if scope == "all":
        from .experts import attach_expert_lora

        for layer in model.model.layers:
            attach_expert_lora(layer.mlp.experts, rank, num_adapters=num_adapters)
        model.lora_targets += (
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        )
    model.lora_scope = scope


def configure_gpt_oss_training(
    model: nn.Module,
    *,
    attention: str,
    checkpoint_layers: bool = False,
    experts: str = "eager",
    expert_compute: DType = DType.BF16,
    expert_grad_rounding: str = "stochastic",
    fuse_dense: bool = False,
) -> None:
    """Select GPT-OSS attention, expert execution and decoder recomputation."""
    if not isinstance(model, GptOssLM) or model.backbone.config.model_type != "gpt_oss":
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
    configure_experts(model.backbone, experts, compute=expert_compute)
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
            from loom.kernels.fa4 import register_fa4

            implementation = register_fa4()
        model.backbone.set_attn_implementation(implementation)
    if fuse_dense or getattr(model, "loom_fuse_dense", False):
        from .dense import configure_dense

        configure_dense(model.backbone, fuse_dense)
        model.loom_fuse_dense = fuse_dense
    if checkpoint_layers:
        # Frozen token embeddings have no gradient in LoRA runs. The non-reentrant
        # implementation still propagates gradients to adapters inside the block.
        kwargs: dict[str, object] = {"use_reentrant": False}
        if model.num_adapters > 1:
            from loom.layers.adapter_routing import checkpoint_adapter_context

            kwargs["context_fn"] = checkpoint_adapter_context
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )


def build_gpt_oss(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
    *,
    expert_weights: str | None = None,
    parallelism: Parallelism | None = None,
) -> GptOssLM:
    device = torch.device(device)
    if device.type != "meta":
        require_training_gpu(device)
    config = gpt_oss_config(name)
    if weights == "pretrained":
        from .checkpoint import (
            CHECKPOINT_ID,
            CHECKPOINT_REVISION,
            load_pretrained,
        )

        options = {}
        if parallelism is not None and parallelism.ep > 1 and expert_weights == "mxfp4":
            import torch.distributed as dist

            if dist.is_initialized():
                parallelism.validate_runtime(dist.get_world_size())
                total = config.num_local_experts
                if total % parallelism.ep:
                    raise ValueError(
                        f"{total} GPT-OSS experts cannot be evenly sharded over EP{parallelism.ep}"
                    )
                local = total // parallelism.ep
                start = (dist.get_rank() % parallelism.ep) * local
                options["expert_range"] = (start, start + local)
        causal_lm = load_pretrained(
            device, dtype, expert_weights=expert_weights or "bf16", **options
        )
        model = GptOssLM(causal_lm)
        model.base_model_name_or_path = CHECKPOINT_ID
        model.base_model_revision = CHECKPOINT_REVISION
        return model
    return GptOssLM(random_causal_lm(config, device, dtype))
