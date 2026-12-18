from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from loom import BlockScaledTensor, LoRAConfig
from loom.checkpoint import load_adapter, save_adapter
from loom.engine import PackedDocuments
from loom.flops import FlopBatch
from loom.layers.linear import LoRALinear
from loom.models import build_model
from loom.models.vision import VisionEncoder
from loom.train import ActivationCheckpointing

from .attention import Attention
from .checkpoint import Mistral5Config
from .loader import INDEX, _checkpoint_key, load_weights
from .model import Mistral5
from .moe import DenseMLP, ShortcutMoE
from .vision import _pixels


@pytest.mark.parametrize(
    ("name", "layers", "sparse", "moe", "parameters", "bias_on_logits"),
    [
        ("mistral-5-nano-preview", 40, 8, 28, 95_192_439_007, False),
        ("mistral-5-flash-preview", 52, 12, 36, 422_234_747_435, True),
    ],
)
def test_presets(
    name: str, layers: int, sparse: int, moe: int, parameters: int, bias_on_logits: bool
) -> None:
    adapter = LoRAConfig(32)
    model = build_model(name, device="meta", lora_adapters=[adapter])
    assert isinstance(model, Mistral5)
    assert (
        sum(p.numel() for p in model.parameters() if not p.requires_grad) == parameters
    )
    assert len(model.layers) == layers
    assert len(model.expert_banks()) == moe
    assert (
        sum(isinstance(layer.attention, Attention) for layer in model.decoder_layers())
        == sparse
    )
    layer = model.decoder_layers()[3]
    assert isinstance(layer.attention, Attention)
    assert isinstance(layer.attention.wk, LoRALinear)
    assert not isinstance(layer.attention.indexer.wk, LoRALinear)
    assert isinstance(layer.mlp, ShortcutMoE)
    assert isinstance(layer.mlp.shared_experts.w1, LoRALinear)
    assert layer.mlp.gate.bias_on_logits == bias_on_logits
    assert layer.mlp.experts.expert_lora is None
    precision = model.expert_precision(pretrained=True)
    assert precision["resident_dtype"] == "mxfp4"
    assert precision["forward_activation_dtype"] == "mxfp8"
    assert model.pad_token_id == 11
    assert model.max_seq_len == 1048576
    assert model.base_model_name_or_path.startswith("mistralai/NemoChonk-")
    batch = FlopBatch(lengths=(273, 4096), lora=adapter)
    assert model.flop_count(batch).total == sum(
        model.flop_count(FlopBatch(lengths=(n,), lora=adapter)).total
        for n in batch.lengths
    )


def _tiny() -> Mistral5Config:
    return Mistral5Config(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        hybrid_layer_pattern="M-M*E",
        gdp_heads=2,
        gdp_key_dim=8,
        gdp_value_dim=4,
        n_heads=2,
        head_dim=8,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=3,
        expert_hidden_dim=64,
        expert_latent_dim=32,
        num_experts=4,
        num_experts_per_token=2,
    )


def _snapshot(tmp_path: Path, tensors: dict[str, Tensor]) -> None:
    file = "consolidated.safetensors"
    save_file(tensors, tmp_path / file)
    (tmp_path / INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, file)})
    )


def test_consolidated_ep_shard(tmp_path: Path) -> None:
    c = _tiny()
    with torch.device("meta"):
        model = Mistral5(c, (2, 4)).requires_grad_(False)
    tensors = {
        _checkpoint_key(name, c.blocks): torch.ones(p.shape, dtype=p.dtype)
        for name, p in model.named_parameters()
        if not isinstance(p, BlockScaledTensor)
    }
    tensors["layers.1.ffn.ffn.w1.weight"].fill_(13)
    tensors["layers.2.attention_connection.writer.discount.retention_logit"].fill_(7)
    tensors["layers.3.shortcut_moe_reader.read_logit"].fill_(17)
    tensors["layers.3.shared_experts.w2.weight"].fill_(19)
    tensors["output.weight"].fill_(3)
    for i in (2, 3):
        for j, n, k in ((1, 64, 32), (2, 32, 64)):
            prefix = f"layers.3.experts.{i}.w{j}"
            tensors[prefix + ".weight"] = torch.full(
                (n, k // 2), i * 10 + j, dtype=torch.uint8
            )
            tensors[prefix + ".weight_scale"] = torch.full(
                (n, k // 32), 127 + j, dtype=torch.uint8
            )
    _snapshot(tmp_path, tensors)
    load_weights(model, tmp_path, torch.device("cpu"))
    assert all(not p.is_meta for p in model.parameters())
    layers = model.decoder_layers()
    assert isinstance(layers[0].mlp, DenseMLP)
    assert isinstance(layers[2].mlp, ShortcutMoE)
    assert layers[0].mlp.w1.weight[0, 0] == 13
    assert layers[1].attention_connection.retention_logit[0] == 7
    assert layers[2].shortcut_moe_reader.read_logit[0] == 17
    assert layers[2].mlp.shared_experts.w2.weight[0, 0] == 19
    assert model.lm_head.weight[0, 0] == 3
    bank = model.expert_banks()[0]
    assert isinstance(bank.gate_up_proj, BlockScaledTensor)
    assert isinstance(bank.down_proj, BlockScaledTensor)
    assert bank.gate_up_proj.blocks[:, 0, 0, 0].tolist() == [21, 31]
    assert bank.down_proj.scales[:, :, 0].unique().tolist() == [129]


def test_decoder_replay() -> None:
    torch.manual_seed(15)
    model = Mistral5(_tiny()).requires_grad_(False)
    for name, p in model.named_parameters():
        if isinstance(p, BlockScaledTensor):
            p.blocks.random_(0, 256)
            p.scales.fill_(121)
        elif "gate.weight" in name or "logit" in name:
            p.normal_(std=0.1)
    model.attach_adapters((LoRAConfig(4),))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    ids = torch.randint(0, 64, (1, 12))
    packed = PackedDocuments.from_lengths((5, 7), "cpu")
    params = [p for p in model.parameters() if p.requires_grad]

    def run() -> tuple[Tensor, ...]:
        logits = model(ids, packed=packed)
        return logits, *torch.autograd.grad(logits.square().mean(), params)

    expected = run()
    assert all(t.isfinite().all() for t in expected)
    torch.testing.assert_close(expected[0][:, 5:], model(ids[:, 5:]))
    model.checkpointing = ActivationCheckpointing.LAYER
    torch.testing.assert_close(run(), expected, atol=0, rtol=0)


def test_adapter_round_trip(tmp_path: Path) -> None:
    model = Mistral5(_tiny())
    model.base_model_name_or_path = "test-mistral5"
    model.attach_adapters((LoRAConfig(4),))
    params = [p for p in model.parameters() if p.requires_grad]
    expected = [torch.nn.init.normal_(p).detach().clone() for p in params]
    save_adapter(model, tmp_path)
    targets = json.loads((tmp_path / "adapter_config.json").read_text())[
        "target_modules"
    ]
    # The trainable key projection shares its leaf name with the frozen indexer.
    assert "layers.2.attention.wk" in targets and "wk" not in targets
    for p in params:
        torch.nn.init.zeros_(p)
    load_adapter(model, tmp_path)
    torch.testing.assert_close(params, expected, rtol=0, atol=0)


def test_vision_rounds_before_patch_alignment() -> None:
    rgb = torch.zeros(3, 15, 60, dtype=torch.uint8)
    assert _pixels(rgb, stride=2, limit=26).shape == (3, 8, 26)


def test_vision_mixed_axis_resize() -> None:
    rgb = torch.tensor([0, 30, 60, 90, 120, 150], dtype=torch.uint8).expand(3, 1, 6)
    # With height growing, OpenCV samples two pixels per column even at 3:1 shrink.
    expected = torch.tensor([[20.0, 110.0], [20.0, 110.0]])
    red = _pixels(rgb, stride=2, limit=2)[0]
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
    state = {
        "vision_encoder.patch_conv.weight": torch.randn(8, 3, 2, 2),
        "vision_encoder.ln_pre.weight": torch.ones(8),
        "pre_mm_projector_norm.weight": torch.ones(8),
        "patch_merger.merging_layer.weight": torch.randn(8, 32),
        "vision_language_adapter.w_in.weight": torch.randn(32, 8),
        "vision_language_adapter.w_out.weight": torch.randn(32, 32),
    }
    prefix = "vision_encoder.transformer.layers.0."
    for name in ("attention_norm", "ffn_norm"):
        state[prefix + name + ".weight"] = torch.ones(8)
    for name in (
        "attention.wq",
        "attention.wk",
        "attention.wv",
        "attention.wo",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
    ):
        state[prefix + name + ".weight"] = torch.randn(8, 8)
    _snapshot(tmp_path, state)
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
    v = torch.randn_like(u)
    dy = torch.randn_like(u)

    def evaluate(device: str) -> tuple[Tensor, ...]:
        connection.to(device)
        streams = x.to(device).requires_grad_()
        update = u.to(device).requires_grad_()
        extra = v.to(device).requires_grad_()
        y = connection(connection.write(streams, update, extra))
        grads = torch.autograd.grad(y, (streams, update, extra), dy.to(device))
        return tuple(t.cpu() for t in (y, *grads))

    torch.testing.assert_close(evaluate("cuda"), evaluate("cpu"), rtol=2e-6, atol=2e-6)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    "policy", [ActivationCheckpointing.PREACT_MXFP8, ActivationCheckpointing.LAYER]
)
def test_packed_update_replay(policy: ActivationCheckpointing) -> None:
    from loom import Microbatch, Trainer, TrainingConfig
    from loom.models._testing_batch_invariance import make_model

    device = torch.device("cuda", torch.cuda.current_device())
    config = TrainingConfig(microbatch_tokens=512, activation_checkpointing=policy)
    batch = Microbatch(
        input_ids=(torch.arange(386, device=device) * 19 % 1024)[None],
        packed=PackedDocuments.from_lengths((113, 273), device),
        adapter_slots=torch.tensor([0, 1], device=device),
        sr_seed=123,
    )

    def run() -> tuple[Tensor, ...]:
        model = make_model("mistral5", device)
        with Trainer(model, config) as trainer:
            loss = trainer.forward_backward(batch)["loss_sum"]
            params = [p for p in model.parameters() if p.grad is not None]
            grads = torch.cat([p.grad.flatten() for p in params if p.grad is not None])
            before = torch.cat([p.detach().flatten() for p in params])
            trainer.optim_step()
            updated = torch.cat([p.detach().flatten() for p in params])
            assert torch.isfinite(grads).all()
            assert not torch.equal(before, updated)
            return loss, grads, updated

    first, second = run(), run()
    for a, b in zip(first, second, strict=True):
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
