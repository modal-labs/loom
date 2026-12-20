from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from loom import BlockScaledTensor, LoRAConfig
from loom.checkpoint import load_adapter, save_adapter
from loom.flops import FlopBatch
from loom.layers.linear import LoRALinear
from loom.models import build_model
from loom.models._testing_batch_invariance import MISTRAL5_CONFIG
from loom.models.vision import VisionEncoder

from .attention import Attention
from .loader import INDEX, _checkpoint_key, load_weights
from .model import Mistral5
from .moe import ShortcutMoE
from .vision import _pixels


@pytest.mark.parametrize(
    ("name", "parameters", "bias_on_logits"),
    [
        ("mistral-5-nano-preview", 95_192_439_007, False),
        ("mistral-5-flash-preview", 422_234_747_435, True),
    ],
)
def test_presets(name: str, parameters: int, bias_on_logits: bool) -> None:
    model = build_model(name, device="meta", lora_adapters=[LoRAConfig(32)])
    assert isinstance(model, Mistral5)
    frozen = (p for p in model.parameters() if not p.requires_grad)
    assert sum(p.numel() for p in frozen) == parameters
    layer = model.decoder_layers()[3]
    assert isinstance(layer.attention, Attention)
    assert isinstance(layer.attention.wk, LoRALinear)
    assert not isinstance(layer.attention.indexer.wk, LoRALinear)
    assert isinstance(layer.mlp, ShortcutMoE)
    assert layer.mlp.gate.bias_on_logits == bias_on_logits
    assert isinstance(layer.mlp.shared_experts.w1, LoRALinear)
    c = model.config
    for bank in model.expert_banks():
        adapter = bank.expert_lora
        assert adapter is not None
        assert adapter.up_B.shape == (c.num_experts, c.expert_hidden_dim, 32)
        assert adapter.down_A.shape == (c.num_experts, 32, c.expert_hidden_dim)
        assert adapter.up_A.shape == adapter.down_B.T.shape == (32, c.expert_latent_dim)
        assert set(dict(adapter.named_parameters())) == {
            "up_A",
            "up_B",
            "down_A",
            "down_B",
        }


def test_mlp_adapter_round_trip(tmp_path: Path) -> None:
    c = MISTRAL5_CONFIG
    model = Mistral5(c)
    model.base_model_name_or_path = "test-mistral5"
    config = LoRAConfig(4, train_attn=False, train_unembed=False)
    model.attach_adapters((config,))
    adapter = model.expert_banks()[0].expert_lora
    assert adapter is not None
    # W1's shared A runs once per token. Its B and both W2 factors run per route.
    dense = sum(
        p.numel()
        for name, p in model.named_parameters()
        if p.requires_grad and ".expert_lora." not in name
    )
    routed = config.rank * (
        c.expert_latent_dim
        + c.num_experts_per_token * (2 * c.expert_hidden_dim + c.expert_latent_dim)
    )
    batch = FlopBatch(lengths=(3, 7), lora=config)
    assert model.flop_count(batch).backward_weight == 2 * batch.tokens * (
        dense + routed
    )

    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_()
        save_adapter(model, tmp_path)
        saved = [p.clone() for p in adapter.parameters()]
        for p in adapter.parameters():
            p.zero_()
        load_adapter(model, tmp_path)
    torch.testing.assert_close(list(adapter.parameters()), saved)
    metadata = json.loads((tmp_path / "loom_adapter_config.json").read_text())
    assert set(metadata["expert_axis"]) == {"up_proj", "down_proj"}


def _snapshot(path: Path, tensors: dict[str, Tensor]) -> None:
    file = "consolidated.safetensors"
    save_file(tensors, path / file)
    index = {"weight_map": dict.fromkeys(tensors, file)}
    (path / INDEX).write_text(json.dumps(index))


def test_consolidated_ep_shard(tmp_path: Path) -> None:
    c = MISTRAL5_CONFIG
    with torch.device("meta"):
        model = Mistral5(c, (2, 4)).requires_grad_(False)
    tensors = {
        _checkpoint_key(name, c.blocks): torch.ones(p.shape, dtype=p.dtype)
        for name, p in model.named_parameters()
        if not isinstance(p, BlockScaledTensor)
    }
    tensors["layers.1.ffn.ffn.w1.weight"].fill_(13)
    tensors["layers.2.attention_connection.writer.discount.retention_logit"].fill_(7)
    # Only the local experts are present. Their W1 rows are not interleaved.
    latent, hidden = c.expert_latent_dim, c.expert_hidden_dim
    for i in (2, 3):
        for j, n, k in ((1, hidden, latent), (2, latent, hidden)):
            prefix = f"layers.2.experts.{i}.w{j}"
            tensors[prefix + ".weight"] = torch.full(
                (n, k // 2), i * 10 + j, dtype=torch.uint8
            )
            tensors[prefix + ".weight_scale"] = torch.full(
                (n, k // 32), 127 + j, dtype=torch.uint8
            )
    _snapshot(tmp_path, tensors)
    load_weights(model, tmp_path, torch.device("cpu"))
    assert all(not p.is_meta for p in model.parameters())
    assert model.get_parameter("layers.0.mlp.w1.weight")[0, 0] == 13
    assert model.decoder_layers()[1].attention_connection.retention_logit[0] == 7
    bank = model.expert_banks()[0]
    assert isinstance(bank.gate_up_proj, BlockScaledTensor)
    assert isinstance(bank.down_proj, BlockScaledTensor)
    assert bank.gate_up_proj.blocks[:, 0, 0, 0].tolist() == [21, 31]
    assert bank.down_proj.scales.unique().tolist() == [129]

    # The trainable key projection shares its leaf name with the frozen indexer.
    model.attach_adapters((LoRAConfig(4), LoRAConfig(3, train_mlp=False)))
    adapter = bank.expert_lora
    assert adapter is not None and adapter.adapter_for_slot(1).rank == 0
    assert adapter.up_B.shape == (2, hidden, 4)
    assert adapter.down_A.shape == (2, 4, hidden)
    shards = set(model.expert_sharded_parameters())
    assert {adapter.up_B, adapter.down_A} <= shards
    assert not {adapter.up_A, adapter.down_B} & shards
    out = tmp_path / "adapter"
    save_adapter(model, out, base_model_name_or_path="test-mistral5", adapter_slot=1)
    targets = json.loads((out / "adapter_config.json").read_text())["target_modules"]
    assert "layers.1.attention.wk" in targets and "wk" not in targets


def test_vision_resize() -> None:
    rgb = torch.zeros(3, 15, 60, dtype=torch.uint8)
    assert _pixels(rgb, stride=2, limit=26).shape == (3, 8, 26)
    # With height growing, OpenCV samples two pixels per column even at 3:1 shrink.
    rgb = torch.tensor([0, 30, 60, 90, 120, 150], dtype=torch.uint8).expand(3, 1, 6)
    red = _pixels(rgb, stride=2, limit=2)[0]
    expected = torch.tensor([[20.0, 110.0], [20.0, 110.0]])
    torch.testing.assert_close(red, (expected / 255 - 0.48145466) / 0.26862954)


def test_vision_row_delimiters(tmp_path: Path) -> None:
    config = {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "max_image_size": 28,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "rope_theta": 10000,
    }
    (tmp_path / "params.json").write_text(json.dumps({"vision_encoder": config}))
    block = "vision_encoder.transformer.layers.0"
    weights = {
        "vision_encoder.patch_conv.weight": torch.randn(8, 3, 2, 2),
        "vision_encoder.ln_pre.weight": torch.ones(8),
        f"{block}.attention_norm.weight": torch.ones(8),
        f"{block}.ffn_norm.weight": torch.ones(8),
        "pre_mm_projector_norm.weight": torch.ones(8),
        "patch_merger.merging_layer.weight": torch.randn(8, 32),
        "vision_language_adapter.w_in.weight": torch.randn(32, 8),
        "vision_language_adapter.w_out.weight": torch.randn(32, 32),
    }
    for module, names in (("attention", "qkvo"), ("feed_forward", "123")):
        for name in names:
            weights[f"{block}.{module}.w{name}.weight"] = torch.randn(8, 8)
    _snapshot(tmp_path, weights)
    tower = VisionEncoder("mistral-5-nano-preview", "cpu", tmp_path)
    tokens, image = tower.encode(
        torch.tensor([1, 10, 2]), torch.zeros(4, 7, 11, dtype=torch.uint8)
    )
    assert tokens.tolist() == [1, 10, 10, 10, 12, 10, 10, 10, 13, 2]
    assert image.indices.tolist() == [1, 2, 3, 5, 6, 7]
    assert image.features.shape == (6, 32)
    assert image.features.isfinite().all()


@pytest.mark.gpu
def test_residual_adjoint() -> None:
    from .residual import Connection

    torch.manual_seed(317)
    connection = Connection()
    for p in connection.parameters():
        p.normal_()
    x = torch.randn(1, 13, 3, 5632)
    u = torch.randn(1, 13, 5632)
    v, dy = torch.randn_like(u), torch.randn_like(u)

    def evaluate(device: str) -> tuple[Tensor, ...]:
        connection.to(device)
        args = tuple(t.to(device).requires_grad_() for t in (x, u, v))
        y = connection(connection.write(*args))
        grads = torch.autograd.grad(y, args, dy.to(device))
        return tuple(t.cpu() for t in (y, *grads))

    torch.testing.assert_close(evaluate("cuda"), evaluate("cpu"), rtol=2e-6, atol=2e-6)
