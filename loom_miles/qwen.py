"""Hybrid text checkpoint and canonical LoRA metadata shared by Miles and Loom."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

from loom.layers.lora_config import LoRAConfig
from loom.models import PRESETS
from loom.models.qwen3_5.checkpoint import HybridPreset, Qwen3_5MoePreset, Qwen3_5Preset
from loom.models.qwen3_5.model import Qwen3_5
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.models.qwen4.checkpoint import Qwen4MoePreset


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"


def register_config() -> None:
    if Qwen4MoeConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)


FAMILIES = {
    "qwen3_5": Qwen3_5Preset,
    "qwen3_5_moe": Qwen3_5MoePreset,
    "qwen4_moe": Qwen4MoePreset,
}


def local_preset(config: Any) -> HybridPreset:
    """Match renamed local snapshots by text architecture, independent of directory."""
    text = config.get_text_config()
    if any(getattr(c, "quantization_config", None) for c in (config, text)):
        raise ValueError("Hybrid Qwen requires BF16 weights")
    # The loader builds the pinned architecture. Reject changes to operations
    # that would leave every weight shape intact but change the model.
    gate = getattr(text, "output_gate_type", None) or text.hidden_act
    expected_gate = "sigmoid" if config.model_type == "qwen4_moe" else "silu"
    if (
        text.hidden_act not in ("swish", "silu")
        or ("silu" if gate == "swish" else gate) != expected_gate
        or not getattr(text, "attn_output_gate", True)
    ):
        raise ValueError("Unsupported hybrid Qwen activation or output gate")
    fields = (
        "hidden_size",
        "max_position_embeddings",
        "attention_bias",
        "vocab_size",
        "num_hidden_layers",
        "layer_types",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "intermediate_size",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "tie_word_embeddings",
        "linear_conv_kernel_dim",
        "rms_norm_eps",
        "attention_dropout",
        "norm_topk_prob",
    )
    if config.model_type == "qwen4_moe":
        fields += (
            "eos_token_id",
            "hc_count",
            "hc_lowrank",
            "indexer_budget",
            "indexer_compress_ratio",
            "indexer_head_dim",
            "indexer_kv_heads",
            "indexer_n_heads",
            "ple_layer_ids",
            "ple_conv_kernel_size",
            "ple_embed_dim",
            "heads_per_ngram",
            "ngram_size",
            "ngram_vocab_size_base",
            "split_ngram_parts",
            "make_ngram_vocab_size_divisible_by",
        )
    for preset in PRESETS.values():
        if isinstance(preset, FAMILIES[config.model_type]):
            known = preset.config()
            if all(
                getattr(text, k, None) == getattr(known, k, None) for k in fields
            ) and all(
                (text.rope_parameters or {}).get(key) == value
                for key, value in (known.rope_parameters or {}).items()
            ):
                return preset
    raise ValueError("Local Qwen text configuration does not match a Loom preset")


def tokenizer_options(checkpoint: str) -> dict[str, str]:
    for preset in PRESETS.values():
        if isinstance(preset, Qwen4MoePreset) and checkpoint == preset.checkpoint:
            return {
                "subfolder": preset.tokenizer_subfolder,
                "revision": preset.revision,
            }
    if (Path(checkpoint) / Qwen4MoePreset.tokenizer_subfolder).is_dir():
        return {"subfolder": Qwen4MoePreset.tokenizer_subfolder}
    return {}


def resolve_targets(args: Any, config: Any) -> list[str]:
    """Use Miles' hybrid target layout without instantiating a second model."""
    from miles.utils.lora.hf_lora_targets import (
        exclude_hf_lora_targets,
        expand_packed_hf_lora_targets,
        get_hf_lora_targets,
        parse_lora_targets,
        resolve_hf_lora_targets,
    )

    layout = config.to_dict()
    if config.model_type == "qwen4_moe":
        # Qwen4 indexed attention uses the same Q/K/V/O and GDN checkpoint paths.
        layout["model_type"] = "qwen3_5_moe"
        text = layout["text_config"]
        text["layer_types"] = [
            "full_attention" if kind == "indexed_attention" else kind
            for kind in text["layer_types"]
        ]
    targets = parse_lora_targets(args.target_modules)
    if targets:
        targets = expand_packed_hf_lora_targets(
            targets, list(get_hf_lora_targets(layout).mlp)
        )
    selected = resolve_hf_lora_targets(layout, target_modules=targets)
    return exclude_hf_lora_targets(
        selected, parse_lora_targets(args.exclude_modules) or [], reject_partial=True
    )


def lora_config(args: Any, model: Qwen3_5) -> LoRAConfig:
    """An adapter must select complete projection groups across all matching layers."""
    prefix = "model.language_model.layers.*."
    qkvo = {f"self_attn.{n}_proj" for n in "qkvo"}
    gdn = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"}
    gates = {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}
    sparse = isinstance(model, Qwen3_5Moe)
    mlp = {
        "mlp." + ("shared_expert." if sparse else "") + n
        for n in model.lora_mlp_targets
    }
    if sparse:
        mlp |= {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    supported = qkvo | gdn | gates | mlp
    selected = set()
    for target in args.hf_lora_targets or ():
        if target == "lm_head":
            continue
        paths = {p for p in supported if target in (prefix + p, p.rsplit(".", 1)[-1])}
        if not paths:
            raise ValueError(f"Unsupported hybrid Qwen LoRA target {target!r}")
        selected.update(paths)
    attention = selected - mlp
    if attention:
        if attention not in (qkvo, qkvo | gdn, qkvo | gdn | gates):
            raise ValueError(
                "Qwen attention LoRA requires Q/K/V/O. Select all GDN projections together, optionally including both in_proj_a and in_proj_b"
            )
        # Explicit Q/K/V/O leaves do not opt in to the GDN projections.
        # Miles' attention group includes GDN but leaves decay and beta frozen.
        model.lora_attention_targets = tuple(
            sorted(p.rsplit(".", 1)[-1] for p in attention)
        )
    if selected & mlp:
        if selected & mlp != mlp:
            raise ValueError(
                "Qwen MLP LoRA requires every MLP projection, including shared and routed experts"
            )
        if sparse and not args.experts_shared_outer_loras:
            raise ValueError("Expert LoRA requires --experts-shared-outer-loras")
    return LoRAConfig(
        rank=args.lora_rank,
        train_attn=bool(attention),
        train_mlp=bool(selected & mlp),
        train_unembed="lm_head" in (args.hf_lora_targets or ()),
        alpha=args.lora_alpha,
    )
