from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.block_scaled_tensor import BlockScaledTensor
from loom.flops import FlopBatch
from loom.kernels.attention import AttentionBackend
from loom.layers.kda import KDA
from loom.layers.linear import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.layers.mla import MLA
from loom.models import build_model

from .checkpoint import KimiConfig
from .loader import load_weights
from .model import KimiK3


@pytest.mark.parametrize(
    ("preset", "backend", "eps", "parameters"),
    [
        ("kimi-k3", AttentionBackend.FA4, 1e-6, 2_779_484_478_208),
        ("kimi-k3.1-pro", AttentionBackend.SPARSE_MLA, 1e-5, 2_779_663_004_416),
    ],
)
def test_kimi_text_and_latent_expert_layout(
    preset: str, backend: AttentionBackend, eps: float, parameters: int
) -> None:
    adapter = LoRAConfig(rank=32)
    model = build_model(preset, device="meta", lora_adapters=[adapter])
    assert isinstance(model, KimiK3)
    model.configure_context_parallel()
    assert model.cp_attention_backend == backend
    layers = model.decoder_layers()
    assert len(layers) == 93
    assert [
        i for i, layer in enumerate(layers) if isinstance(layer.self_attn, MLA)
    ] == [*range(3, 92, 4), 92]
    assert [i for i, layer in enumerate(layers) if layer.new_block] == list(
        range(0, 93, 12)
    )
    assert isinstance(layers[0].self_attn, KDA)
    assert isinstance(layers[3].self_attn, MLA)
    assert (layers[3].self_attn.indexer is None) == (backend == AttentionBackend.FA4)
    assert layers[3].self_attn.q_a_layernorm.eps == eps
    assert layers[3].self_attn.kv_a_layernorm.eps == eps
    assert layers[0].self_attn.A_log.shape == (128,)
    assert layers[0].block_sparse_moe is None
    assert layers[0].mlp is not None and isinstance(layers[0].mlp.up_proj, LoRALinear)
    moe = layers[3].block_sparse_moe
    assert moe is not None
    assert moe.gate.weight.shape == (896, 7168)
    assert moe.experts.gate_up_proj.shape == (896, 6144, 3584)
    assert moe.experts.expert_lora is not None
    assert moe.experts.expert_lora.down_A.shape == (896, 32, 3072)
    assert isinstance(moe.shared_experts.gate_proj, LoRALinear)
    assert not moe.routed_expert_down_proj.weight.requires_grad
    assert (
        sum(p.numel() for p in model.parameters() if not p.requires_grad) == parameters
    )
    batch = FlopBatch(lengths=(675, 8000), lora=adapter)
    assert model.flop_count(batch).total == sum(
        model.flop_count(FlopBatch(lengths=(n,), lora=adapter)).total
        for n in batch.lengths
    )


def test_kimi_mxfp4_latent_ep_shard(tmp_path: Path) -> None:
    c = KimiConfig(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        vocab_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        mla_layers=(0, 1),
        num_experts=8,
        num_experts_per_token=2,
        routed_expert_hidden_size=64,
        q_lora_rank=128,
        kv_lora_rank=128,
        index_n_heads=2,
    )
    with torch.device("meta"):
        model = KimiK3(c, (6, 8)).bfloat16().requires_grad_(False)
    tensors = {}
    for name, param in model.named_parameters():
        if not isinstance(param, BlockScaledTensor):
            prefix = (
                "language_model."
                if name == "lm_head.weight"
                else "language_model.model."
            )
            tensors[prefix + name] = torch.ones(param.shape, dtype=param.dtype)
    root = "language_model.model.layers.1.block_sparse_moe.experts"
    for i in (6, 7):
        for j, n, k in ((1, 128, 64), (3, 128, 64), (2, 64, 128)):
            prefix = f"{root}.{i}.w{j}"
            tensors[f"{prefix}.weight_packed"] = torch.full(
                (n, k // 2), 10 * i + j, dtype=torch.uint8
            )
            tensors[f"{prefix}.weight_scale"] = torch.full(
                (n, k // 32), 127 + j, dtype=torch.uint8
            )
    file = "model.safetensors"
    save_file(tensors, tmp_path / file)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, file)})
    )
    load_weights(model, tmp_path, torch.device("cpu"), stage_dense=True)
    assert all(not p.is_meta for p in model.parameters())
    bank = model.expert_banks()[0]
    assert isinstance(bank.gate_up_proj, BlockScaledTensor)
    assert isinstance(bank.down_proj, BlockScaledTensor)
    assert bank.gate_up_proj.blocks[:, :4, 0, 0].tolist() == [
        [61, 63, 61, 63],
        [71, 73, 71, 73],
    ]
    assert bank.gate_up_proj.scales[1, :2, 0].tolist() == [128, 130]
    assert bank.down_proj.blocks[:, 0, 0, 0].tolist() == [62, 72]
