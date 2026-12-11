"""Optional Transformers reference models for the Loom benchmark."""

from importlib.metadata import version

import torch
from torch import Tensor

from .models import BenchmarkLM, _count_expert_rows


def attach_gpt_oss_lora(model, rank, scope):
    """Freeze base weights, then install attention and optionally expert factors."""
    from .layers import attach_lora

    if scope == "all":
        model.lora_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    attach_lora(model, rank)
    if scope == "all":
        from .expert_lora import attach_expert_lora

        for layer in model.model.layers:
            attach_expert_lora(layer.mlp.experts, rank)
        model.lora_targets += (
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        )
    model.lora_scope = scope


def _transformer_config(name: str):
    try:
        from transformers import DeepseekV3Config, GptOssConfig
    except ImportError as error:
        raise ImportError(
            "Install the models extra to run Transformers model presets"
        ) from error

    if name == "deepseek-v3-tiny":
        return DeepseekV3Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=32,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=16,
            n_shared_experts=1,
            n_routed_experts=8,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            use_cache=False,
        )

    # In Transformers 4.57.6 the other dimension and RoPE defaults already
    # match openai/gpt-oss-20b. No checkpoint or remote code is fetched.
    tiny = name == "gpt-oss-tiny"
    return GptOssConfig(
        num_hidden_layers=2 if tiny else 24,
        num_local_experts=4 if tiny else 32,
        num_experts_per_tok=2 if tiny else 4,
        hidden_size=64 if tiny else 2880,
        intermediate_size=64 if tiny else 2880,
        vocab_size=512 if tiny else 201088,
        head_dim=16 if tiny else 64,
        num_attention_heads=4 if tiny else 64,
        num_key_value_heads=2 if tiny else 8,
        pad_token_id=None if tiny else 199999,
        eos_token_id=None if tiny else 200002,
        use_cache=False,
    )


class TransformersLM(BenchmarkLM):
    lora_targets = ("q_proj", "v_proj")

    def __init__(self, causal_lm, lora_rank):
        super().__init__()
        config = causal_lm.config
        self.transformers_version = version("transformers")
        if config.model_type == "deepseek_v3":
            # Empty DeepSeek experts are skipped entirely during full training.
            self.ddp_find_unused_parameters = lora_rank == 0
            self.lora_targets = (
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
            )
        self.pad_token_id = config.pad_token_id or 0
        self.model = causal_lm.model
        self.lm_head = causal_lm.lm_head
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings

    @property
    def backbone(self):
        return self.model

    def forward_hidden(self, input_ids: Tensor, *, packed=None) -> Tensor:
        kwargs = {}
        if packed is not None:
            if self.backbone.config._attn_implementation != "loom_fa4":
                raise ValueError(
                    "packed documents require GPT-OSS varlen FA4 attention"
                )
            kwargs.update(
                position_ids=packed.position_ids,
                loom_packed_documents=packed,
                # The FA4 offsets and layer window encode these masks.
                attention_mask={"full_attention": None, "sliding_attention": None},
            )
        return self.backbone(
            input_ids=input_ids, use_cache=False, **kwargs
        ).last_hidden_state

    def estimate_flops(self, sequence_lengths):
        from .flops import transformers_model_flops

        return transformers_model_flops(self, sequence_lengths)

    def expert_row_counts(self, input_ids: Tensor, *, packed=None) -> Tensor:
        config = self.backbone.config
        if config.model_type == "deepseek_v3":
            routers = [
                layer.mlp.gate
                for layer in self.backbone.layers
                if hasattr(layer.mlp, "gate")
            ]
            return _count_expert_rows(
                self, input_ids, routers, config.n_routed_experts, indices_slot=0
            )
        routers = [layer.mlp.router for layer in self.backbone.layers]
        return _count_expert_rows(
            self,
            input_ids,
            routers,
            config.num_local_experts,
            indices_slot=1,
            packed=packed,
        )


def configure_gpt_oss_training(
    model, *, attention, checkpoint_layers, experts="eager", fuse_dense=False
):
    """Select GPT-OSS attention, expert execution and decoder recomputation."""
    if (
        not isinstance(model, TransformersLM)
        or model.backbone.config.model_type != "gpt_oss"
    ):
        raise ValueError(
            "attention and decoder checkpoint options require a GPT-OSS model"
        )
    if attention not in ("eager", "flex", "fa4"):
        raise ValueError("GPT-OSS attention must be eager, flex or fa4")
    if (
        attention != "eager"
        and model.backbone.embed_tokens.weight.device.type != "cuda"
    ):
        raise ValueError(
            f"GPT-OSS {attention} attention requires CUDA for attention sinks"
        )
    from .gpt_oss_experts import configure_experts

    configure_experts(model.backbone, experts)
    implementation = "flex_attention" if attention == "flex" else attention
    if attention == "fa4":
        from .fa4 import register_fa4

        implementation = register_fa4()
    model.backbone.set_attn_implementation(implementation)
    if fuse_dense or getattr(model, "loom_fuse_dense", False):
        from .gpt_oss_dense import configure_dense

        configure_dense(model.backbone, fuse_dense)
        model.loom_fuse_dense = fuse_dense
    if checkpoint_layers:
        # Frozen token embeddings have no gradient in LoRA runs. The non-reentrant
        # implementation still propagates gradients to adapters inside the block.
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def build_transformers_model(
    name, device, dtype, weights, lora_rank, *, expert_weights=None
):
    if weights == "pretrained":
        from .gpt_oss_checkpoint import (
            CHECKPOINT_ID,
            CHECKPOINT_REVISION,
            load_pretrained,
        )

        causal_lm = load_pretrained(
            device, dtype, expert_weights=expert_weights or "bf16"
        )
    else:
        config = _transformer_config(name)
        from transformers import AutoModelForCausalLM

        # Initialize 20B directly on the target device in the requested dtype.
        with torch.device(device):
            causal_lm = AutoModelForCausalLM.from_config(
                config, dtype=dtype, attn_implementation="eager"
            )
    model = TransformersLM(causal_lm, lora_rank)
    if weights == "pretrained":
        model.base_model_name_or_path = CHECKPOINT_ID
        model.base_model_revision = CHECKPOINT_REVISION
    return model
