"""GPT-OSS presets, training backends and expert routing diagnostics."""

from torch import Tensor

from . import _count_expert_rows
from .transformers import TransformersLM, random_causal_lm, transformers_library


def gpt_oss_config(name: str):
    # In Transformers 4.57.6 the other dimension and RoPE defaults already
    # match openai/gpt-oss-20b. No checkpoint or remote code is fetched.
    tiny = name == "gpt-oss-tiny"
    return transformers_library().GptOssConfig(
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


class GptOssLM(TransformersLM):
    lora_targets = ("q_proj", "v_proj")

    def forward_hidden(self, input_ids: Tensor, *, packed=None) -> Tensor:
        if packed is None:
            return super().forward_hidden(input_ids)
        if self.backbone.config._attn_implementation != "loom_fa4":
            raise ValueError("packed documents require GPT-OSS varlen FA4 attention")
        return self.backbone(
            input_ids=input_ids,
            use_cache=False,
            position_ids=packed.position_ids,
            loom_packed_documents=packed,
            # FA4 derives the document and window masks from the varlen offsets.
            attention_mask={"full_attention": None, "sliding_attention": None},
        ).last_hidden_state

    def expert_row_counts(self, input_ids: Tensor, *, packed=None) -> Tensor:
        config = self.backbone.config
        routers = [layer.mlp.router for layer in self.backbone.layers]
        return _count_expert_rows(
            self,
            input_ids,
            routers,
            config.num_local_experts,
            indices_slot=1,
            packed=packed,
        )


def attach_gpt_oss_lora(model, rank, scope):
    """Freeze base weights, then install attention and optionally expert factors."""
    from ..layers import attach_lora

    if scope == "all":
        model.lora_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    attach_lora(model, rank)
    if scope == "all":
        from ..layers.expert_lora import attach_expert_lora

        for layer in model.model.layers:
            attach_expert_lora(layer.mlp.experts, rank)
        model.lora_targets += (
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        )
    model.lora_scope = scope


def configure_gpt_oss_training(
    model, *, attention, checkpoint_layers, experts="eager", fuse_dense=False
):
    """Select GPT-OSS attention, expert execution and decoder recomputation."""
    if not isinstance(model, GptOssLM) or model.backbone.config.model_type != "gpt_oss":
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
    from ..layers.gpt_oss_experts import configure_experts

    configure_experts(model.backbone, experts)
    implementation = "flex_attention" if attention == "flex" else attention
    if attention == "fa4":
        from ..kernels.fa4 import register_fa4

        implementation = register_fa4()
    model.backbone.set_attn_implementation(implementation)
    if fuse_dense or getattr(model, "loom_fuse_dense", False):
        from ..layers.gpt_oss_dense import configure_dense

        configure_dense(model.backbone, fuse_dense)
        model.loom_fuse_dense = fuse_dense
    if checkpoint_layers:
        # Frozen token embeddings have no gradient in LoRA runs. The non-reentrant
        # implementation still propagates gradients to adapters inside the block.
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def build_gpt_oss(name, device, dtype, weights, *, expert_weights=None):
    if weights == "pretrained":
        from .gpt_oss_checkpoint import (
            CHECKPOINT_ID,
            CHECKPOINT_REVISION,
            load_pretrained,
        )

        causal_lm = load_pretrained(
            device, dtype, expert_weights=expert_weights or "bf16"
        )
        model = GptOssLM(causal_lm)
        model.base_model_name_or_path = CHECKPOINT_ID
        model.base_model_revision = CHECKPOINT_REVISION
        return model
    return GptOssLM(random_causal_lm(gpt_oss_config(name), device, dtype))
