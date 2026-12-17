"""Dense Qwen3 decoders with packed attention and per-projection LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import Qwen3Config

from loom.flops import FlopBatch, FlopCount
from loom.hardware import require_training_gpu
from loom.layers.linear import attach_configured_lora, linear_flops
from loom.layers.transformer import attention_flops
from loom.numerics import DType

from ..decoder import Decoder
from .checkpoint import PRESETS, fp8_model
from .dense import MLP, Qwen3Attention, RMSNorm

if TYPE_CHECKING:
    from loom.layers.lora_config import LoRAConfig
    from loom.train import TrainingConfig


class Qwen3(Decoder[Qwen3Config, MLP]):
    lora_attention_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_mlp_targets = ("gate_proj", "up_proj", "down_proj")

    def __init__(
        self, config: Qwen3Config, *, device: torch.device | str, dtype: torch.dtype
    ) -> None:
        super().__init__(
            config,
            lambda i: Qwen3Attention(config, i, dtype),
            lambda: MLP(config, dtype),
            lambda: RMSNorm(config.hidden_size, config.rms_norm_eps, dtype),
            device=device,
            dtype=dtype,
        )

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
        self.document_lora = len(configs) > 1
        for layer in self.decoder_layers():
            layer.self_attn.batch_invariant = self.document_lora

    def configure_training(self, config: TrainingConfig) -> None:
        if config.parallelism.ep > 1 or config.expert_compute != DType.BF16:
            raise ValueError("Dense Qwen3 requires EP1 and no expert kernels")
        policy = config.activation_checkpointing
        self.checkpointing = policy
        for layer in self.decoder_layers():
            layer.mlp.save_preactivation = policy.preactivation if policy else None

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
    from transformers import AutoConfig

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
        model = fp8_model(config, torch.device(device), checkpoint, revision)
    else:
        model = Qwen3(config, device="meta", dtype=dtype)
        model.load_safetensors(checkpoint, torch.device(device), revision=revision)
    model.base_model_name_or_path = str(checkpoint)
    if revision is not None:
        model.base_model_revision = revision
    return model.train()


def build_qwen3(
    name: str,
    device: torch.device | str,
    dtype: torch.dtype,
    weights: str,
    *,
    directory: Path | None = None,
) -> Qwen3:
    device = torch.device(device)
    preset = PRESETS[name]
    if preset.fp8:
        if dtype != torch.bfloat16:
            raise ValueError("Qwen3 FP8 requires BF16 activations")
        if device.type == "meta" and directory is None:
            return fp8_model(preset.config(), device, preset.checkpoint)
        if weights != "pretrained":
            raise ValueError("Qwen3 FP8 requires pretrained weights")
    if device.type != "meta":
        require_training_gpu(device)
    if weights == "pretrained":
        if directory is not None:
            return load_pretrained(directory, device, dtype)
        return load_pretrained(
            preset.checkpoint, device, dtype, revision=preset.revision
        )
    return Qwen3(preset.config(), device=device, dtype=dtype)
