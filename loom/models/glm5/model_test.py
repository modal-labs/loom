from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.flops import FlopBatch
from loom.kernels.rounding_rng import SeedGenerator
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.kda import KDA
from loom.layers.linear import LoRALinear, MXFP8Linear
from loom.layers.lora_config import LoRAConfig
from loom.layers.mla import MLA
from loom.models import build_model
from loom.models.moe import LayerRouting
from loom.models.mxfp8 import configure_mxfp8_training

from .checkpoint import Glm5Config
from .loader import load_weights
from .model import Glm5, MoE


@pytest.mark.parametrize("flash", [False, True])
def test_text_layout_and_adapter_coverage(flash: bool) -> None:
    adapter = LoRAConfig(rank=17)
    model = build_model(
        "glm-5.3-flash" if flash else "glm-5.3", device="meta", lora_adapters=[adapter]
    )
    assert isinstance(model, Glm5)
    layers = model.decoder_layers()
    assert len(layers) == (45 if flash else 78)
    assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == (
        313_326_811_966 if flash else 743_377_019_904
    )
    assert sum(isinstance(layer.self_attn, KDA) for layer in layers) == (
        34 if flash else 0
    )
    sources = [
        i
        for i, layer in enumerate(layers)
        if isinstance(layer.self_attn, MLA) and layer.self_attn.indexer is not None
    ]
    assert sources == (list(range(3, 45, 4)) if flash else [0, 1, *range(2, 78, 4)])
    dense = {k for k, m in model.named_modules() if isinstance(m, LoRALinear)}
    experts = {k for k, m in model.named_modules() if isinstance(m, ExpertLoRA)}
    prefix = "model.language_model" if flash else "model"
    shared = f"{prefix}.layers.3.mlp.shared_experts.up_proj"
    assert shared in dense and f"{prefix}.layers.0.mlp.down_proj" in dense
    assert len(experts) == len(layers) - 3
    assert all(".indexer." not in k and ".gate." not in k for k in dense)
    model.validate_adapter_snapshot(experts, dense)
    with pytest.raises(ValueError, match="adapters"):
        model.validate_adapter_snapshot(experts, dense - {shared})
    with pytest.raises(ValueError, match="adapters"):
        model.validate_adapter_snapshot(set(), dense)
    together = model.flop_count(FlopBatch(lengths=(2003, 3073), lora=adapter))
    a, b = (
        model.flop_count(FlopBatch(lengths=(n,), lora=adapter)) for n in (2003, 3073)
    )
    assert together == a + b and together.backward_weight > 0


def test_flash_full_finetuning(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model("glm-5.3-flash", device="meta", weights="pretrained")
    assert isinstance(model, Glm5)
    for name, param in model.named_parameters():
        selector = ".indexer." in name or name.endswith(".e_score_correction_bias")
        assert param.requires_grad != selector, name

    monkeypatch.setattr("loom.models.mxfp8.training_gpu_family", lambda _: "blackwell")
    model.rounding_rng = SeedGenerator(42)
    configure_mxfp8_training(model, enabled=True)
    assert all(
        bank.training_grad_rng is model.rounding_rng for bank in model.expert_banks()
    )
    assert isinstance(model.decoder_layers()[0].self_attn.o_proj, MXFP8Linear)
    model.lm_head.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="fully trainable"):
        configure_mxfp8_training(model, enabled=True)
    with pytest.raises(ValueError, match="requires LoRA"):
        build_model("glm-5.3", device="cpu")


def test_flash_frozen_experts() -> None:
    def build(freeze: bool) -> Glm5:
        model = build_model(
            "glm-5.3-flash", device="meta", weights="pretrained", freeze_experts=freeze
        )
        assert isinstance(model, Glm5)
        return model

    model, full = build(True), build(False)
    for (name, param), reference in zip(
        model.named_parameters(), full.parameters(), strict=True
    ):
        routed = ".mlp.experts." in name
        assert param.requires_grad == (reference.requires_grad and not routed), name
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 8_838_802_174
    count = full.flop_count(FlopBatch(lengths=(2003,)))
    frozen = model.flop_count(FlopBatch(lengths=(2003,), freeze_experts=True))
    # 42 routed layers, 8 routes per token, three 4096 by 2048 projections.
    skipped = 42 * 2 * 2003 * 8 * 3 * 4096 * 2048
    assert count.backward_weight - frozen.backward_weight == skipped
    assert (frozen.forward, frozen.backward_activation) == (
        count.forward,
        count.backward_activation,
    )
    with pytest.raises(ValueError, match="freeze_experts"):
        build_model("glm-5.3-flash", device="meta", lora_rank=8, freeze_experts=True)


def test_fp8_checkpoint_local_experts_and_router(tmp_path: Path) -> None:
    c = Glm5Config(
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        q_lora_rank=64,
        kv_lora_rank=128,
        num_attention_heads=2,
        index_n_heads=2,
    )
    with torch.device("meta"):
        model = Glm5(c, (2, 4)).bfloat16().requires_grad_(False)
    tensors = {
        name: torch.zeros(param.shape, dtype=param.dtype)
        for name, param in model.named_parameters()
        if ".experts." not in name
    }
    # The rotary tail occupies a partial 128-row scale block.
    key = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
    tensors[key] = torch.ones(192, 128).to(torch.float8_e4m3fn)
    tensors[key + "_scale_inv"] = torch.tensor([[0.5], [2.0]])
    for e in (2, 3):
        for i, projection in enumerate(("gate", "up", "down")):
            key = f"model.layers.0.mlp.experts.{e}.{projection}_proj.weight"
            tensors[key] = torch.full((128, 128), e).to(torch.float8_e4m3fn)
            tensors[key + "_scale_inv"] = torch.tensor([[2.0**i]])
    file = "model.safetensors"
    save_file(tensors, tmp_path / file)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, file)})
    )
    load_weights(model, tmp_path, torch.device("cpu"))
    (layer,) = model.decoder_layers()
    assert isinstance(layer.self_attn, MLA)
    assert layer.self_attn.kv_a_proj_with_mqa.weight[::128, 0].tolist() == [0.5, 2.0]
    assert isinstance(layer.mlp, MoE)
    bank = layer.mlp.experts
    assert bank.gate_up_proj[:, :4, 0].tolist() == [[2, 4, 2, 4], [3, 6, 3, 6]]
    assert bank.down_proj[:, 0, 0].tolist() == [8, 12]
    gate = layer.mlp.gate
    gate.weight[:, 0].copy_(torch.tensor([-2.0, -1.0, 0.0, 1.0]))
    gate.weight.requires_grad_(True)
    gate.e_score_correction_bias[0] = 10
    x = torch.ones(1, 128, requires_grad=True)
    routes = LayerRouting()
    scores, ids = gate(x, routes)
    assert sorted(ids[0].tolist()) == [0, 3]
    chosen = gate.weight[ids, 0].float().sigmoid()
    torch.testing.assert_close(scores, 2.5 * chosen / chosen.sum())
    gate.e_score_correction_bias.zero_()
    replay, _ = gate(x, routes)
    torch.testing.assert_close(replay, scores)
    dx, dw = torch.autograd.grad(replay[0, 0], (x, gate.weight))
    assert dx[0, 0] != 0
    assert dw[:, 0].nonzero().flatten().tolist() == [0, 3]
