from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional as F

from loom.flops import FlopBatch
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.kda import KDA
from loom.layers.linear import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.layers.mla import MLA
from loom.layers.moe_config import MoEActivation
from loom.models import build_model
from loom.models.moe import LayerRouting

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
    (dx,) = torch.autograd.grad(replay[0, 0], x)
    assert dx[0, 0] != 0


def _selection(name: str) -> bool:
    return ".indexer." in name or name.endswith("e_score_correction_bias")


def test_flash_full_finetuning_freezes_only_discrete_selections() -> None:
    model = build_model("glm-5.3-flash", device="meta", lora_rank=0)
    assert isinstance(model, Glm5)
    frozen = [k for k, p in model.named_parameters() if not p.requires_grad]
    assert len(frozen) == 11 * 7 + 42 and all(map(_selection, frozen))
    lengths = (2003, 3073)
    lora = model.flop_count(FlopBatch(lengths=lengths, lora=LoRAConfig(rank=17)))
    full = model.flop_count(FlopBatch(lengths=lengths))
    assert full.backward_weight > lora.backward_weight
    base = build_model("glm-5.3", device="meta", lora_rank=0)
    assert not any(p.requires_grad for p in base.parameters())


@pytest.mark.gpu(sm=(100, 103))
def test_flash_full_finetuning_gradients() -> None:
    from loom.engine import PackedDocuments, _deterministic_training

    layers = 8
    c = Glm5Config(
        hidden_size=256,
        vocab_size=512,
        num_hidden_layers=layers,
        first_k_dense_replace=1,
        intermediate_size=512,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        q_lora_rank=128,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        rope_parameters={},
        index_topk=256,
        index_kpool=4,
        activation=MoEActivation.CLAMPED_SWIGLU,
        hc_mult=4,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 128,
            "gate_lower_bound": -5.0,
            "short_conv_kernel_size": 4,
            "kda_layers": tuple(i for i in range(layers) if i % 4 != 3),
        },
    )
    previous = torch.get_default_dtype()
    try:
        # As in the loader, norms follow BF16 and the explicit FP32 vectors stay FP32.
        torch.set_default_dtype(torch.bfloat16)
        model = Glm5(c).cuda()
    finally:
        torch.set_default_dtype(previous)
    torch.manual_seed(5)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.fill_(1)
            else:
                wide = "conv1d" in name or name.endswith("_base")
                p.copy_(torch.randn(p.shape, device=p.device) * (0.5 if wide else 0.05))
    docs = (700, 324)
    ids = torch.randint(0, c.vocab_size, (1, sum(docs)), device="cuda")
    packed = PackedDocuments.from_lengths(docs, ids.device)

    def step() -> dict[str, Tensor | None]:
        model.zero_grad(set_to_none=True)
        logits = model(ids, packed=packed)
        F.cross_entropy(logits.float()[0, :-1], ids[0, 1:]).backward()
        return {k: p.grad for k, p in model.named_parameters() if p.requires_grad}

    model.train_text_parameters()
    with _deterministic_training():
        grads, replay = step(), step()
    assert all(_selection(k) != p.requires_grad for k, p in model.named_parameters())
    for (name, grad), again in zip(grads.items(), replay.values(), strict=True):
        assert grad is not None and again is not None, name
        assert grad.isfinite().all() and grad.count_nonzero(), name
        assert torch.equal(grad, again), name
