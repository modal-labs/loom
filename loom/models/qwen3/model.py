"""Dense Qwen3 decoders with packed attention and per-projection LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from loom.flops import FlopBatch, FlopCount
from loom.hardware import require_training_gpu
from loom.kernels.attention import AttentionBackend
from loom.layers.linear import attach_configured_lora, linear_flops
from loom.layers.transformer import attention_flops
from loom.numerics import DType

from ..transformers import TransformersDecoder, random_hf_model
from .checkpoint import PRESETS, fp8_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3Model

    from loom.layers.lora_config import LoRAConfig
    from loom.train import TrainingConfig

    # nn.ModuleList erases the element type of the decoder stack.
    class Backbone(Qwen3Model):
        layers: Sequence[Qwen3DecoderLayer]


class Qwen3(TransformersDecoder):
    lora_attention_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")

    @property
    def backbone(self) -> Backbone:
        return self.model

    @property
    def fp8(self) -> bool:
        quant = getattr(self.backbone.config, "quantization_config", None)
        return bool(quant and quant.get("quant_method") == "fp8")

    def precision_metrics(
        self, config: TrainingConfig, *, pretrained: bool
    ) -> dict[str, object]:
        dtype = DType.from_torch(self.backbone.embed_tokens.weight.dtype)
        return {"projection_weights": DType.FP8_BLOCK if self.fp8 else dtype}

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def configure_training(self, config: TrainingConfig) -> None:
        from loom.train import ActivationCheckpointing

        from .dense import configure_dense

        if (
            config.parallelism.ep > 1
            or config.experts not in {"auto", "eager"}
            or config.expert_compute != DType.BF16
        ):
            raise ValueError("Dense Qwen3 requires EP1 and no expert kernels")
        cp = config.parallelism.cp > 1 or self.cp_attention_backend is not None
        attention = config.attention
        if attention == AttentionBackend.AUTO:
            weight = self.backbone.embed_tokens.weight
            accelerated = weight.is_cuda and weight.dtype in (
                torch.bfloat16,
                torch.float16,
            )
            attention = (
                AttentionBackend.FA4 if cp or accelerated else AttentionBackend.EAGER
            )
        if cp:
            if attention != AttentionBackend.FA4:
                raise ValueError("Qwen3 context parallelism requires FA4")
            self.configure_context_parallel()
        elif attention == AttentionBackend.FA4:
            from loom.kernels.attention.fa4 import register_fa4

            self.backbone.set_attn_implementation(register_fa4())
        elif attention == AttentionBackend.EAGER:
            self.backbone.set_attn_implementation("eager")
        else:
            raise ValueError("Qwen3 attention must be eager or fa4")
        policy = config.activation_checkpointing
        configure_dense(
            self.backbone,
            enabled=config.fuse_dense,
            save_preactivation=policy.preactivation if policy else None,
        )
        self.set_layer_checkpointing(policy is ActivationCheckpointing.LAYER)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        config = self.backbone.config
        width, intermediate = config.hidden_size, config.intermediate_size
        rank = batch.lora.rank if batch.lora and batch.lora.train_mlp else 0
        input_grad = batch.train_base
        count = FlopCount()
        assert config.layer_types is not None and config.num_key_value_heads is not None
        for layer_type in config.layer_types:
            attn = attention_flops(
                batch,
                width=width,
                heads=config.num_attention_heads,
                kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                window=config.sliding_window
                if layer_type == "sliding_attention"
                else None,
                input_grad=input_grad,
            )
            gate = linear_flops(
                batch, width, intermediate, input_grad=bool(attn.backward), rank=rank
            )
            down = linear_flops(
                batch, intermediate, width, input_grad=bool(gate.backward), rank=rank
            )
            count += attn + gate + gate + down
            input_grad = bool(down.backward)
        return count + linear_flops(
            batch,
            width,
            config.vocab_size,
            rows=batch.tokens - len(batch.lengths),
            input_grad=input_grad,
            rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
        )


def load_pretrained(
    checkpoint: str | Path,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    revision: str | None = None,
) -> Qwen3:
    """Load a local safetensors checkpoint or a pinned Hub revision."""
    from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config

    config = AutoConfig.from_pretrained(
        str(checkpoint),
        revision=revision,
        local_files_only=revision is None,
        use_cache=False,
    )
    if not isinstance(config, Qwen3Config):
        raise ValueError("Expected a dense Qwen3 checkpoint")
    if quant := getattr(config, "quantization_config", None):
        if not isinstance(quant, dict) or quant.get("quant_method") != "fp8":
            raise ValueError("Qwen3 only supports FP8 checkpoint quantization")
        if dtype != torch.bfloat16:
            raise ValueError("Qwen3 FP8 requires BF16 activations")
        hf_model = fp8_model(config, torch.device(device), checkpoint, revision)
    else:
        loaded = AutoModelForCausalLM.from_pretrained(
            str(checkpoint),
            config=config,
            revision=revision,
            local_files_only=revision is None,
            use_safetensors=True,
            dtype=dtype,
            device_map={"": str(device)},
            attn_implementation="eager",
            use_kernels=False,
            output_loading_info=True,
        )
        if not isinstance(loaded, tuple):
            raise RuntimeError("Transformers did not return checkpoint loading info")
        hf_model, info = loaded
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError(f"Qwen3 checkpoint does not match its config: {info}")
    model = Qwen3(hf_model)
    model.base_model_name_or_path = str(checkpoint)
    if revision is not None:
        model.base_model_revision = revision
    return model.train()


def build_qwen3(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
) -> Qwen3:
    device = torch.device(device)
    preset = PRESETS[name]
    if preset.fp8:
        if dtype != torch.bfloat16:
            raise ValueError("Qwen3 FP8 requires BF16 activations")
        if device.type == "meta":
            return Qwen3(fp8_model(preset.config(), device, preset.checkpoint))
        if weights != "pretrained":
            raise ValueError("Qwen3 FP8 requires pretrained weights")
    if device.type != "meta":
        require_training_gpu(device)
    if weights == "pretrained":
        return load_pretrained(
            preset.checkpoint, device, dtype, revision=preset.revision
        )
    return Qwen3(random_hf_model(preset.config(), device, dtype))
