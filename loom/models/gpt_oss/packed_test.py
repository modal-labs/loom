from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from loom import BlockScaledTensor, DType, LoRAConfig
from loom._testing import small_gpt_oss_config
from loom.kernels.moe.weights.mxfp4_decode import decode_weight
from loom.models import build_model
from loom.models.gpt_oss import GptOss
from loom.models.gpt_oss.checkpoint import load_packed_snapshot
from loom.models.gpt_oss.experts import make_experts
from loom.models.gpt_oss.metrics import resident_projection_bytes
from loom.train import TrainingConfig

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.models.moe import ExpertBank


def make_packed(config: GptOssConfig) -> ExpertBank:
    bank = make_experts(config, packed=True)
    with torch.no_grad():
        for p in (bank.gate_up_proj, bank.down_proj):
            assert isinstance(p, BlockScaledTensor)
            p.blocks.random_(0, 256)
            p.scales.random_(119, 125)
        assert bank.gate_up_proj_bias is not None and bank.down_proj_bias is not None
        bank.gate_up_proj_bias.normal_(std=0.03)
        bank.down_proj_bias.normal_(std=0.03)
    return bank


def _packed_model() -> GptOss:
    config = small_gpt_oss_config()
    # Both GPT-OSS projections end in a half-filled 128-wide K tile.
    config.hidden_size, config.intermediate_size = 320, 192
    model = GptOss(config, device="cpu", dtype=torch.bfloat16)
    for layer in model.backbone.layers:
        layer.mlp.experts = make_packed(config)
    return model


@pytest.mark.parametrize("family", ["hopper", None])
def test_packed_experts_use_transient_bf16(
    family: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loom.kernels.moe.torch_mlp import ReloadableWeight
    from loom.layers.moe_graph_weights import ExpertWeights
    from loom.models import moe

    model = _packed_model()
    bank = model.expert_banks()[0]
    original = bank.gate_up_proj
    assert isinstance(original, BlockScaledTensor)
    expected = decode_weight(*original.parts)

    # Exercise the storage policy and routed forward on CPU without launching CUDA.
    monkeypatch.setattr(moe, "training_gpu_family", lambda device: "blackwell")
    model.configure_training(TrainingConfig())
    assert bank.grad_key is not None and bank.forward_dtype == DType.MXFP4
    assert bank.moe_plan is not None
    monkeypatch.setattr(moe, "training_gpu_family", lambda device: family)
    model.configure_training(TrainingConfig())
    assert bank.gate_up_proj is original
    assert bank.weight_format == DType.MXFP4
    assert bank.forward_dtype == bank.backward_dtype == DType.BF16
    assert bank.grad_key is None
    gate, down = bank.operands()
    assert isinstance(gate, ReloadableWeight) and isinstance(down, ReloadableWeight)
    captured = ExpertWeights(gate, down, None, None)
    assert captured.matches(ExpertWeights(*bank.operands(), None, None))
    assert not captured.matches(ExpertWeights(down, gate, None, None))
    other = model.expert_banks()[1]
    assert not captured.matches(ExpertWeights(*other.operands(), None, None))
    torch.testing.assert_close(gate.dequantize(), expected, rtol=0, atol=0)
    states = torch.randn(4, bank.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0, 1], [1, 0], [3, 0], [0, 2]])
    out = bank(states, ids, torch.full_like(ids, 0.5, dtype=torch.bfloat16))
    out.sum().backward()
    assert states.grad is not None and states.grad.isfinite().all()
    precision = model.expert_precision(pretrained=True)
    assert precision["resident_dtype"] == "mxfp4"
    assert (
        precision["forward_arithmetic"]
        == precision["forward_activation_dtype"]
        == precision["input_gradient_arithmetic"]
        == "bf16"
    )
    assert precision["weight_decode"] == "temporary_bf16_projection"
    assert precision["projection_backend"] == (
        "hopper_transient_bf16" if family else "torch_transient_bf16"
    )


@pytest.mark.gpu(sm=(100, 103))
def test_blackwell_packed_experts_use_w4a8() -> None:
    from loom.kernels.moe.weights.blockscaled import NativeMXFP4Weight

    model = _packed_model().to("cuda")
    model.configure_training(TrainingConfig())
    bank = model.expert_banks()[0]
    assert bank.weight_format == bank.forward_dtype == DType.MXFP4
    assert bank.backward_dtype == DType.MXFP8
    original = bank.state_dict()
    with torch.inference_mode():
        gate_up, down = bank.operands()
    assert bank.operands()[0] is gate_up
    precision = model.expert_precision(pretrained=True)
    assert precision["resident_dtype"] == precision["forward_arithmetic"] == "mxfp4"
    assert (
        precision["forward_activation_dtype"]
        == precision["input_gradient_arithmetic"]
        == "mxfp8"
    )
    assert precision["weight_decode"] == "native_blockscaled_mma"
    assert precision["projection_backend"] == "cute_blockscaled_grouped_mm"
    for projection, weight in ((gate_up, bank.gate_up_proj), (down, bank.down_proj)):
        assert isinstance(projection, NativeMXFP4Weight)
        assert isinstance(weight, BlockScaledTensor)
        assert projection.activation_format == DType.MXFP8
        assert projection.shape == weight.shape
        assert projection.forward_operand.qdata.data_ptr() == weight.blocks.data_ptr()
    torch.testing.assert_close(bank.state_dict(), original, rtol=0, atol=0)
    bank.load_state_dict(original)
    assert bank.operands()[0] is not gate_up
    torch.testing.assert_close(bank.state_dict(), original, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_nibble_order_and_power_of_two_scales(device: str) -> None:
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
    actual = decode_weight(blocks.to(device), scales.to(device)).cpu()
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_packed_bank_preserves_router_and_activation_adjoint() -> None:
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    config = small_gpt_oss_config()
    config.hidden_size = config.intermediate_size = 32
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
    weights = torch.softmax(torch.randn(indices.shape, dtype=torch.bfloat16), dim=1)
    hidden = torch.randn(5, 32, dtype=torch.bfloat16)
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
    elements = packed.gate_up_proj.numel() + packed.down_proj.numel()
    assert elements == 4 * 3 * 32**2
    assert resident_projection_bytes(packed) == elements // 32 * 17
    assert not list(packed.buffers())
    checkpoint = packed.state_dict()
    for key in ("gate_up_proj", "down_proj"):
        weight = packed.get_parameter(key)
        assert isinstance(weight, BlockScaledTensor)
        assert not weight.requires_grad and weight.format == DType.MXFP4
        assert key not in checkpoint
        assert checkpoint[key + "_blocks"].data_ptr() == weight.blocks.data_ptr()
        assert checkpoint[key + "_scales"].data_ptr() == weight.scales.data_ptr()


def test_checkpoint_round_trip_preserves_packed_storage_and_rotary_buffers(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    safe = pytest.importorskip("safetensors.torch")
    config = small_gpt_oss_config()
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
    torch.testing.assert_close(model(ids).logits, loaded(ids), atol=0, rtol=0)
    with (
        patch("loom.models.gpt_oss.model.require_training_gpu"),
        patch("huggingface_hub.snapshot_download", side_effect=AssertionError),
    ):
        loaded = build_model(
            "gpt-oss-20b", device="cpu", weights="pretrained", directory=tmp_path
        )
        reserved = build_model(
            "gpt-oss-20b",
            device="cpu",
            weights="pretrained",
            directory=tmp_path,
            max_lora_rank=8,
            num_adapters=2,
        )
    assert isinstance(reserved, GptOss)
    for bank in reserved.expert_banks():
        assert bank.weight_format == DType.MXFP4
        assert not bank.gate_up_proj.requires_grad and not bank.down_proj.requires_grad
    assert loaded.base_model_name_or_path == str(tmp_path)
    assert not hasattr(loaded, "base_model_revision")
    for layer, original_layer in zip(
        loaded.decoder_layers(), model.model.layers, strict=True
    ):
        dense = layer.mlp.experts
        assert all(param.requires_grad for param in dense.parameters())
        for name in ("gate_up_proj", "down_proj"):
            packed = getattr(original_layer.mlp.experts, name)
            weight = getattr(dense, name)
            assert weight.is_contiguous()
            torch.testing.assert_close(
                weight, decode_weight(*packed.parts), rtol=0, atol=0
            )
    torch.testing.assert_close(model(ids).logits, loaded(ids), atol=0, rtol=0)
    # Rank one of EP2 reads its two expert slices directly from this checkpoint.
    start, end = 2, config.num_local_experts
    local = load_packed_snapshot(tmp_path, "cpu", expert_range=(start, end))
    assert local.state_dict().keys() == original.keys()
    for name, value in local.state_dict().items():
        expected = (
            original[name][start:end] if ".mlp.experts." in name else original[name]
        )
        torch.testing.assert_close(value, expected, atol=0, rtol=0, msg=name)

    # Full fine-tuning decodes only those same experts, including their biases.
    with (
        patch("loom.models.gpt_oss.model.require_training_gpu"),
        patch(
            "loom.models.gpt_oss.checkpoint.owned_expert_range",
            return_value=(start, end),
        ),
    ):
        trainable = build_model(
            "gpt-oss-20b", device="cpu", weights="pretrained", directory=tmp_path
        )
    assert isinstance(trainable, GptOss)
    for full, shard in zip(
        loaded.expert_banks(), trainable.expert_banks(), strict=True
    ):
        assert shard.expert_range == (start, end)
        for name, parameter in shard.named_parameters():
            assert parameter.requires_grad
            assert torch.equal(parameter, full.get_parameter(name)[start:end])

    # Loading only the local experts must preserve the EP1 adapter initialization.
    for target in (loaded, local):
        torch.manual_seed(42)
        target.attach_adapters((LoRAConfig(2),))
    for full, shard in zip(loaded.expert_banks(), local.expert_banks(), strict=True):
        assert full.expert_lora is not None and shard.expert_lora is not None
        torch.testing.assert_close(
            shard.expert_lora.down_B, full.expert_lora.down_B, atol=0, rtol=0
        )
        assert not shard.expert_lora.down_A.any()


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("activation_format", [DType.MXFP4, DType.MXFP8])
def test_native_projection_matches_quantized_forward_and_adjoint(
    activation_format: DType,
) -> None:
    from quack.blockscaled.quantize import to_mxfp4

    from loom.kernels.moe.weights.blockscaled import NativeMXFP4Weight
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.kernels.rounding import RoundingKey

    torch.manual_seed(304)
    # Partial scale tiles and one empty expert exercise the ragged SF layout.
    n, k = 192, 320
    blocks = torch.randint(256, (3, n, k // 32, 16), device="cuda", dtype=torch.uint8)
    scales = torch.randint(
        119, 127, blocks.shape[:-1], device="cuda", dtype=torch.uint8
    )
    bank = NativeMXFP4Weight.from_checkpoint(
        blocks, scales, activation_format=activation_format
    )
    if activation_format == DType.MXFP4:
        assert bank.forward_operand.qdata.data_ptr() == blocks.data_ptr()
    x = torch.randn(141, k, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn(141, n, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, 17, 17, 141], device="cuda", dtype=torch.int32)
    y = bank.project(x, cu)
    (dx,) = torch.autograd.grad(y, x, dy)

    if activation_format == DType.MXFP4:
        codes, sf = to_mxfp4(x.detach())
        quant_x = decode_weight(
            codes.reshape(1, len(x), k // 32, 16), sf.view(torch.uint8).unsqueeze(0)
        )[0]
    else:
        quant_x = InklingPackedWeight.quantize(x[None], "mxfp8").dequantize()[0]
    weight = decode_weight(blocks, scales)
    weight_t = InklingPackedWeight.quantize(weight.mT, "mxfp8").dequantize()
    dy8 = InklingPackedWeight.quantize(dy.unsqueeze(0), "mxfp8").dequantize()[0]
    for rows, experts, result in ((quant_x, weight, y), (dy8, weight_t, dx)):
        expected = torch.cat(
            [
                rows[:17].float() @ experts[0].float().T,
                rows[17:].float() @ experts[2].float().T,
            ]
        ).to(result.dtype)
        assert (result.float() - expected).norm() < 5e-4 * expected.float().norm()

    bank = NativeMXFP4Weight.from_checkpoint(
        blocks,
        scales,
        activation_format=activation_format,
        grad_key=RoundingKey(304, x.device),
    )
    rounded = bank.project(x, cu)
    assert torch.equal(rounded, y)
    sr_dx = torch.autograd.grad(rounded, x, dy)[0]
    assert not torch.equal(sr_dx, dx)
    replay_dx = torch.autograd.grad(bank.project(x, cu), x, dy)[0]
    torch.testing.assert_close(replay_dx, sr_dx, rtol=0, atol=0)
