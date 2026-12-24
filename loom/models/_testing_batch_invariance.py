"""Reduced models for packing and prefix tests, using native attention and MoE kernels."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig, Qwen3Config

from loom import BlockScaledTensor, DType, LoRAConfig
from loom._testing import small_mistral5_config, small_muse_glimmer_config
from loom.adapters import set_adapter_layout

if TYPE_CHECKING:
    from .base import Model
    from .gpt_oss.model import GptOss
    from .inkling2.model import Inkling2
    from .moe import RoutedModel
    from .qwen3.model import Qwen3
    from .qwen3_5.model import Qwen3_5
    from .qwen4.model import Qwen4Moe


def _gpt_oss(device: torch.device, packed: bool) -> GptOss:
    from .gpt_oss.model import GptOss, gpt_oss_config

    torch.manual_seed(305)
    config = gpt_oss_config("gpt-oss-20b")
    config.vocab_size, config.pad_token_id, config.eos_token_id = 1024, 0, 91
    config.num_hidden_layers = 2
    config.layer_types = ["sliding_attention", "full_attention"]
    if packed:
        # Preserve the last MXFP8 cast tile of GPT-OSS's 2,880-wide projections.
        config.hidden_size = config.intermediate_size = 832
    else:
        config.hidden_size, config.intermediate_size = 512, 256
    config.num_attention_heads, config.num_key_value_heads = 16, 2
    config.num_local_experts = 8
    model = GptOss(config, device=device, dtype=torch.bfloat16)
    if packed:
        from .gpt_oss.packed import PackedExperts

        for layer in model.decoder_layers():
            weights = PackedExperts(config, device=device)
            for proj in (weights.gate_up_proj, weights.down_proj):
                assert isinstance(proj, BlockScaledTensor)
                proj.blocks.random_(0, 256)
                proj.scales.random_(118, 122)
            layer.mlp.experts = weights
    for bank in model.expert_banks():
        torch.nn.init.normal_(bank.gate_up_proj_bias, std=0.02)
        torch.nn.init.normal_(bank.down_proj_bias, std=0.02)
    return model


def _qwen3(device: torch.device, fp8: bool) -> Qwen3:
    from .qwen3.model import Qwen3

    torch.manual_seed(303)
    config = Qwen3Config(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2 if fp8 else 1,
        num_hidden_layers=2,
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = Qwen3(config, device=device, dtype=torch.bfloat16)
    if fp8:
        from loom.layers.linear import FP8BlockLinear

        config.quantization_config = {"quant_method": "fp8"}
        for name, layer in tuple(model.named_modules()):
            if not name.endswith("_proj") or not isinstance(layer, torch.nn.Linear):
                continue
            weight = layer.weight.detach()
            n, k = weight.shape
            scaled = BlockScaledTensor(
                (weight * 128).to(torch.float8_e4m3fn),
                torch.full((n // 128, k // 128), 1 / 128, device=device),
                format=DType.FP8_BLOCK,
            )
            model.set_submodule(name, FP8BlockLinear(scaled))
    return model


def _qwen4() -> Qwen4Moe:
    from .qwen4.checkpoint import PRESETS
    from .qwen4.model import Qwen4Moe

    config = PRESETS["qwen4-35b-a3b"].config()
    config.vocab_size, config.eos_token_id, config.pad_token_id = 1024, 91, 0
    config.hidden_size = config.ple_embed_dim = 512
    config.hc_lowrank = 64
    config.ngram_vocab_size_base = 64
    config.linear_num_key_heads, config.linear_num_value_heads = 1, 8
    config.num_attention_heads, config.num_key_value_heads = 8, 1
    config.num_experts, config.num_experts_per_tok = 8, 2
    config.moe_intermediate_size = 256
    config.num_hidden_layers = 3
    config.layer_types = ["linear_attention", "linear_attention", "indexed_attention"]
    # Only the longest target crosses the indexer budget. PLE stays in
    # layer two, so its halo also participates in the backward pass.
    config.indexer_budget = 128
    return Qwen4Moe.from_config(config)


def _hybrid(name: str, device: torch.device) -> Qwen3_5:
    from .qwen3_5.sparse import Qwen3_5Moe

    torch.manual_seed(305)
    common: dict = dict(
        vocab_size=1024,
        pad_token_id=0,
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=1,
        linear_num_value_heads=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    if name == "qwen3.5":
        from .qwen3_5.model import Qwen3_5

        model = Qwen3_5.dense(Qwen3_5TextConfig(**common, intermediate_size=1024))
    elif name == "qwen4":
        model = _qwen4()
    else:
        config = Qwen3_5MoeTextConfig(
            **common,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=512,
        )
        model = Qwen3_5Moe.sparse(config, expert_range=None)
    if isinstance(model, Qwen3_5Moe):
        # Checkpoint loading normally populates the empty router and expert weights.
        for block in model._moe_blocks():
            torch.nn.init.normal_(block.gate.weight, std=0.02)
            torch.nn.init.normal_(block.experts.gate_up_proj, std=0.02)
            torch.nn.init.normal_(block.experts.down_proj, std=0.02)
    return model.to(device=device, dtype=torch.bfloat16)


@contextmanager
def _bf16_init(device: torch.device) -> Generator[None]:
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(previous)


def _inkling(device: torch.device) -> Inkling2:
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight

    from .inkling2.checkpoint import Inkling2Config, LoopConfig
    from .inkling2.model import Inkling2

    torch.manual_seed(917)
    config = Inkling2Config(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=6,
        n_layers_per_attn_res_block=3,
        loop_config=LoopConfig(core_start=3, core_end=6, num_passes=2, gate_rank=64),
        intermediate_size=256,
        n_routed_experts=8,
        num_experts_per_tok=2,
        vocab_size=1024,
        unpadded_vocab_size=1024,
        sliding_window_size=128,
        rel_extent=128,
    )
    rank = dist.get_rank() if dist.is_initialized() else 0
    size = dist.get_world_size() if dist.is_initialized() else 1
    local = config.n_routed_experts // size
    with _bf16_init(device):
        model = Inkling2(config, expert_range=(rank * local, (rank + 1) * local))
    model.pad_token_id = 0
    rng = torch.Generator(device=device).manual_seed(175 + rank)
    for layer in model.decoder_layers():
        torch.nn.init.normal_(layer.mlp.gate.weight, std=0.02)
        bank = layer.mlp.experts
        for weight in (bank.w13_weight, bank.w2_weight):
            dense = torch.randn(weight.shape, device=device, generator=rng)
            packed = InklingPackedWeight.quantize(dense * 0.02, weight.format)
            weight.blocks.copy_(packed.values)
            weight.scales.copy_(packed.block_scales)
            if packed.expert_scales is not None:
                assert weight.expert_scales is not None
                weight.expert_scales.copy_(packed.expert_scales)
    return model


def _mla(name: str) -> RoutedModel:
    # Keep the native head dimensions. The smaller expert banks fit on two GPUs.
    common: dict = dict(
        vocab_size=1024, hidden_size=512, q_lora_rank=128, moe_intermediate_size=256
    )
    if name == "kimi-k3":
        from .kimi_k3.checkpoint import KimiConfig
        from .kimi_k3.model import KimiK3

        return KimiK3(
            KimiConfig(
                **common,
                pad_token_id=0,
                num_hidden_layers=2,
                num_attention_heads=8,
                intermediate_size=512,
                routed_expert_hidden_size=512,
                num_experts=8,
                num_experts_per_token=2,
                index_topk=0,
                mla_layers=(1,),
            )
        )
    common.update(num_hidden_layers=1, n_routed_experts=8, num_experts_per_tok=2)
    if name == "deepseek":
        from .deepseek_v41.checkpoint import DeepseekV41Config
        from .deepseek_v41.model import DeepseekV41

        return DeepseekV41(
            DeepseekV41Config(
                **common,
                o_lora_rank=128,
                engram_layer_ids=(),
                compress_ratios=(2,),
                kv_source_layer_ids=(0,),
                index_source_layer_ids=(0,),
            )
        )
    common.update(pad_token_id=0, first_k_dense_replace=0)
    if name == "kimi-k2":
        from .kimi_k2.checkpoint import KimiK2Config
        from .kimi_k2.model import KimiK2

        return KimiK2(KimiK2Config(**common, num_attention_heads=8))

    from .glm5.checkpoint import PRESETS
    from .glm5.model import Glm5

    if name == "glm-5.4-mxfp8":
        common.update(
            hidden_size=6144,
            q_lora_rank=2048,
            n_routed_experts=16,
            num_experts_per_tok=8,
            moe_intermediate_size=1024,
        )
    if name == "glm-5.3-flash":
        # Preserve the real router width and fan-out. A two-term sum hides
        # changes in the EP reduction tree when saving outputs for backward.
        common.update(hidden_size=4096, n_routed_experts=16, num_experts_per_tok=8)
    elif name in ("glm-5.4", "glm-5.4-mxfp8"):
        common.update(
            index_topk=128,  # Exercise sparse selection and short causal prefixes.
            loop_prelude_layers=0,
            loop_layers=1,
            loop_coda_layers=0,
        )
    return Glm5(replace(PRESETS[name].config(), **common))


def _quantized(name: str, device: torch.device) -> RoutedModel:
    torch.manual_seed(842)
    if name == "mistral5":
        from .mistral5.model import Mistral5

        with _bf16_init(device):
            model = Mistral5(small_mistral5_config())
    else:
        with _bf16_init(device):
            model = _mla(name)
    if name == "glm-5.4-mxfp8":
        from .glm5.loader import _pack_linears

        projections = {
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "o_proj",
            "wq_b",
            "up_proj",
            "gate_proj",
            "down_proj",
        }
        _pack_linears(
            model,
            {
                f"{path}.weight_scale_inv"
                for path, _ in model.named_modules()
                if path.rsplit(".", 1)[-1] in projections
            },
        )
    # Populate normally checkpoint-backed tensors, including finite native
    # blocks with nonzero scales and explicit FP32 expert logits.
    model.requires_grad_(False)
    for key, p in model.named_parameters():
        if isinstance(p, BlockScaledTensor):
            if p.format == DType.MXFP8:
                p.blocks.copy_(torch.randn(p.shape, device=device))
                p.scales.fill_(121)  # 2**-6
                continue
            p.blocks.random_(0, 256)
            if p.expert_scales is not None:
                p.scales.fill_(0.5)
                p.expert_scales.fill_(0.02)
            else:
                p.scales.fill_(120)
        elif "norm" not in key:
            torch.nn.init.normal_(p, std=0.02)
    return model


def make_model(
    name: str, device: torch.device, *, full_finetuning: bool = False
) -> Model:
    if name in ("gpt-oss", "gpt-oss-mxfp4", "gpt-oss-single"):
        model = _gpt_oss(device, packed=name != "gpt-oss")
    elif name in ("qwen3", "qwen3-fp8"):
        model = _qwen3(device, fp8=name == "qwen3-fp8")
    elif name == "inkling":
        model = _inkling(device)
    elif name == "muse-glimmer-1.5":
        from .muse_glimmer.model import MuseGlimmer

        torch.manual_seed(521)
        config = small_muse_glimmer_config()
        config.vocab_size = config.intermediate_size = 1024
        config.hidden_size = 512
        # Keep the released 16:1 query-to-KV ratio and cross the window in short packs.
        config.num_attention_heads, config.head_dim = 32, 128
        config.sliding_window = 128
        model = MuseGlimmer(config, device=device, dtype=torch.bfloat16)
    elif name in ("qwen3.5", "qwen3.5-moe", "qwen3.5-reserved", "qwen4"):
        model = _hybrid(name, device)
    else:
        model = _quantized(name, device)

    if full_finetuning:
        excluded = model.full_finetuning_exclusions()
        for param in model.parameters():
            param.requires_grad_(param not in excluded)
        return model

    reserved = name == "qwen3.5-reserved"
    ranks = (7,) if name == "gpt-oss-single" else (7, 13 if reserved else 16, 8)
    configs = tuple(LoRAConfig(r, train_mlp=slot != 2) for slot, r in enumerate(ranks))
    if reserved:
        model.max_lora_rank = 32
        model.attach_adapters((LoRAConfig(32),) * 3)
        set_adapter_layout(model, configs)
    else:
        model.attach_adapters(configs)
    # Zero-initialized factors hide differences in their partner's gradient and dX.
    for name, param in model.named_parameters():
        if "lora_B" in name or name.endswith((".gate_B", ".up_B", ".down_A")):
            torch.nn.init.normal_(param, std=0.02)
    return model
