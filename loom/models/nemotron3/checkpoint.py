"""Text decoder layouts for NVIDIA's BF16 Nemotron 3 releases."""

from __future__ import annotations

from dataclasses import dataclass

from ..base import ModelPreset


def _layers(pattern: str) -> tuple[str, ...]:
    names = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}
    return tuple(names[symbol] for symbol in pattern)


@dataclass(frozen=True, kw_only=True)
class Nemotron3Config:
    layers_block_type: tuple[str, ...]
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    mamba_num_heads: int
    vocab_size: int = 131072
    pad_token_id: int = 0
    max_position_embeddings: int = 262144
    layer_norm_epsilon: float = 1e-5
    head_dim: int = 128
    mamba_head_dim: int = 64
    ssm_state_size: int = 128
    n_groups: int = 8
    conv_kernel: int = 4
    use_conv_bias: bool = True
    use_bias: bool = False
    mamba_hidden_act: str = "silu"
    mamba_proj_bias: bool = False
    # Chunking of the reference scan. Loom's scan picks its own, so only the
    # oracle in the tests reads it.
    chunk_size: int = 128
    # dt is not clamped. The releases were pre-trained with Megatron-LM, whose
    # mixer runs the mamba_ssm kernels with dt_limit (0, inf), as NVIDIA's
    # remote code for Nano and Super does. Transformers' port, the only loader
    # for Ultra, clamps below at time_step_min (1e-3).
    time_step_limit: tuple[float, float] = (0.0, float("inf"))
    n_routed_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    moe_shared_expert_intermediate_size: int = 0
    moe_latent_size: int | None = None
    routed_scaling_factor: float = 1.0

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layers_block_type)


@dataclass(frozen=True)
class Nemotron3Preset(ModelPreset):
    layout: Nemotron3Config


class Nemotron3MoePreset(Nemotron3Preset):
    has_experts = True


PRESETS = {
    "nemotron3-nano-4b": Nemotron3Preset(
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        Nemotron3Config(
            layers_block_type=_layers("M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"),
            hidden_size=3136,
            intermediate_size=12544,
            num_attention_heads=40,
            num_key_value_heads=8,
            mamba_num_heads=96,
            mamba_head_dim=80,
            chunk_size=256,
        ),
    ),
    "nemotron3-nano-30b-a3b": Nemotron3MoePreset(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
        Nemotron3Config(
            layers_block_type=_layers(
                "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
            ),
            hidden_size=2688,
            intermediate_size=1856,
            num_attention_heads=32,
            num_key_value_heads=2,
            mamba_num_heads=64,
            n_routed_experts=128,
            num_experts_per_tok=6,
            moe_intermediate_size=1856,
            moe_shared_expert_intermediate_size=3712,
            routed_scaling_factor=2.5,
        ),
    ),
    "nemotron3-super-120b-a12b": Nemotron3MoePreset(
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        "2dc98e2afe4face0e4ce40972a915c45368bd34a",
        Nemotron3Config(
            layers_block_type=_layers(
                "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*"
                "EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME"
            ),
            hidden_size=4096,
            intermediate_size=2688,
            num_attention_heads=32,
            num_key_value_heads=2,
            mamba_num_heads=128,
            n_routed_experts=512,
            num_experts_per_tok=22,
            moe_intermediate_size=2688,
            moe_shared_expert_intermediate_size=5376,
            moe_latent_size=1024,
            routed_scaling_factor=5.0,
        ),
    ),
    "nemotron3-ultra-550b-a55b": Nemotron3MoePreset(
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        "77df655d5e9f8362164ed14dd8b48f8bce657498",
        Nemotron3Config(
            layers_block_type=_layers(
                "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*"
                "EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
            ),
            hidden_size=8192,
            intermediate_size=5120,
            num_attention_heads=64,
            num_key_value_heads=2,
            mamba_num_heads=256,
            n_routed_experts=512,
            num_experts_per_tok=22,
            moe_intermediate_size=5120,
            moe_shared_expert_intermediate_size=10240,
            moe_latent_size=2048,
            routed_scaling_factor=5.0,
        ),
    ),
}
