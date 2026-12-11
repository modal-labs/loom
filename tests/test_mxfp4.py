import json

import pytest
import torch

from loom.kernels.mxfp4_reference import decode_weight
from loom.layers.mxfp4 import PackedExperts
from loom.models.gpt_oss_checkpoint import load_packed_snapshot


def tiny_config():
    transformers = pytest.importorskip("transformers")
    return transformers.GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        use_cache=False,
    )


def make_packed(config):
    bank = PackedExperts(config)
    with torch.no_grad():
        for n, v in bank.named_buffers():
            if n.endswith("_blocks"):
                v.random_(0, 256)
            else:
                v.random_(119, 125)
        for p in bank.parameters():
            p.normal_(std=0.03)
    return bank


def test_nibble_order_and_power_of_two_scales():
    # Nibble IDs increase from zero to 15 twice in source coefficient order.
    pairs = [low + ((low + 1) << 4) for low in range(0, 16, 2)] * 2
    blocks = (
        torch.tensor(pairs, dtype=torch.uint8)
        .view(1, 1, 1, 16)
        .expand(1, 2, 1, 16)
        .contiguous()
    )
    scales = torch.tensor([[[126], [128]]], dtype=torch.uint8)
    expect = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6] * 2,
        dtype=torch.bfloat16,
    )
    reference = torch.stack([expect * 0.5, expect * 2]).unsqueeze(0)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        actual = decode_weight(blocks.to(device), scales.to(device)).cpu()
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_packed_bank_preserves_router_and_activation_adjoint():
    config = tiny_config()
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    torch.manual_seed(13)
    packed = make_packed(config)
    dense = GptOssExperts(config).to(torch.bfloat16).requires_grad_(False)
    for key in ["gate_up_proj", "down_proj"]:
        value = decode_weight(
            getattr(packed, key + "_blocks"), getattr(packed, key + "_scales")
        )
        getattr(dense, key).copy_(value.transpose(1, 2))
        getattr(dense, key + "_bias").copy_(getattr(packed, key + "_bias"))
    # Expert 2 receives zero assignments. Expert 0 occurs in every token.
    indices = torch.tensor([[0, 1], [3, 0], [1, 0], [0, 1], [0, 3]])
    weights = torch.softmax(torch.randn(5, 4, dtype=torch.bfloat16), dim=1)
    hidden = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    projection = torch.randn_like(hidden)
    results = []
    for provider in [dense, packed]:
        adapter = torch.eye(32, dtype=torch.float32).requires_grad_()
        x = hidden.clone().requires_grad_()
        w = weights.clone().requires_grad_()
        result = provider(x @ adapter.to(x.dtype), indices, w)
        (result * projection).sum().backward()
        results.append((result, x.grad, w.grad, adapter.grad))
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, atol=0.003, rtol=0.02)
    assert packed.logical_weight_elements == 4 * 3 * 32**2
    assert set(dict(packed.named_buffers())) == {
        "gate_up_proj_blocks",
        "gate_up_proj_scales",
        "down_proj_blocks",
        "down_proj_scales",
    }


def test_checkpoint_round_trip_preserves_packed_storage_and_rotary_buffers(tmp_path):
    pytest.importorskip("accelerate")
    transformers = pytest.importorskip("transformers")
    safe = pytest.importorskip("safetensors.torch")
    config = tiny_config()
    model = transformers.AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    for layer in model.model.layers:
        layer.mlp.experts = make_packed(config)
    config.save_pretrained(tmp_path)
    original = model.state_dict()
    split = len(original) // 2
    index = {}
    for i, group in enumerate((list(original)[:split], list(original)[split:])):
        name = f"weights-{i}.safetensors"
        safe.save_file({k: original[k] for k in group}, tmp_path / name)
        index.update(dict.fromkeys(group, name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    loaded = load_packed_snapshot(tmp_path, "cpu")
    assert all(v.device.type == "cpu" for v in loaded.buffers())
    assert original.keys() == loaded.state_dict().keys()
    for k, v in loaded.state_dict().items():
        torch.testing.assert_close(original[k], v, atol=0, rtol=0)
    ids = torch.tensor([[1, 3, 5]])
    torch.testing.assert_close(model(ids).logits, loaded(ids).logits, atol=0, rtol=0)
