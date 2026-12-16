from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from loom.adapters import AdapterSlot
from loom.block_scaled_tensor import BlockScaledTensor
from loom.engine import PackedDocuments, _deterministic_training
from loom.flops import FlopBatch
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.numerics import DType
from loom.train import ActivationCheckpointing, ActivationOffload, TrainingConfig

from . import Qwen3, load_pretrained


def _write_fp8_checkpoint(
    directory: Path, *, tied: bool = True
) -> dict[str, torch.Tensor]:
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        hidden_size=256,
        intermediate_size=384,
        head_dim=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=256,
        tie_word_embeddings=tied,
        use_cache=False,
    )
    hf = Qwen3ForCausalLM(config).bfloat16()
    config.quantization_config = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    config.save_pretrained(directory)
    state = hf.state_dict()
    for key, value in list(state.items()):
        if key.endswith("_proj.weight"):
            n, k = value.shape
            state[key] = (value * 128).to(torch.float8_e4m3fn)
            state[key + "_scale_inv"] = torch.full(
                (n // 128, k // 128), 1 / 128, dtype=torch.bfloat16
            )
    if tied:
        del state["lm_head.weight"]
    save_file(state, directory / "model.safetensors")
    return state


@pytest.mark.parametrize("tied", [True, False])
def test_fp8_checkpoints_preserve_components_with_lora(
    tmp_path: Path, tied: bool
) -> None:
    from safetensors.torch import save_file

    state = _write_fp8_checkpoint(tmp_path, tied=tied)
    if not tied:
        # Place scales in a different shard from their weights.
        index = {
            k: "scales.safetensors"
            if k.endswith("_scale_inv")
            else "weights.safetensors"
            for k in state
        }
        (tmp_path / "model.safetensors").unlink()
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        for shard in set(index.values()):
            save_file(
                {k: v for k, v in state.items() if index[k] == shard}, tmp_path / shard
            )
    model = load_pretrained(tmp_path, "cpu", torch.bfloat16)
    assert model.fp8 and not any(p.requires_grad for p in model.parameters())
    model.attach_adapters((LoRAConfig(4),))
    assert (model.lm_head.weight is model.backbone.embed_tokens.weight) == tied
    packed = [p for p in model.parameters() if isinstance(p, BlockScaledTensor)]
    assert len(packed) == 7 and all(p.format == DType.FP8_BLOCK for p in packed)
    actual = model.state_dict()
    for key, value in state.items():
        if key.endswith(".weight_scale_inv"):
            value = value.float()
        assert value.dtype == actual[key].dtype
        assert torch.equal(value.view(torch.uint8), actual[key].view(torch.uint8))


@pytest.mark.parametrize(
    "name,parameters,tied",
    [
        ("qwen3-4b", 4_022_468_096, True),
        ("qwen3-8b", 8_190_735_360, False),
        ("qwen3-4b-fp8", 4_022_468_096, True),
        ("qwen3-8b-fp8", 8_190_735_360, False),
    ],
)
def test_qwen3_presets(name: str, parameters: int, tied: bool) -> None:
    model = build_model(name, device="meta")
    assert isinstance(model, Qwen3)
    assert model.fp8 == name.endswith("-fp8")
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert (model.lm_head.weight is model.backbone.embed_tokens.weight) == tied

    # Qwen3-4B projects 2560 hidden channels into 32 heads of width 128.
    # The logits omit the last token of each independent document.
    width = model.backbone.config.hidden_size
    layers = len(model.decoder_layers())
    projections = parameters - (1 if tied else 2) * width * model.vocab_size
    projections -= layers * (2 * width + 2 * 128) + width  # RMSNorm
    batch = FlopBatch(lengths=(3, 5))
    dense = 2 * (8 * projections + 6 * width * model.vocab_size)
    attention = layers * 4 * 32 * 128 * (6 + 15)
    assert model.flop_count(batch).total == 3 * (dense + attention)


@reference_attention()
def test_packed_adapters_replay_independent_documents(tmp_path: Path) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(17)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=48,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=73,
        tie_word_embeddings=True,
        use_cache=False,
    )
    stock = Qwen3ForCausalLM(config)
    stock.set_attn_implementation("eager")
    stock.save_pretrained(tmp_path)
    loaded = load_pretrained(tmp_path, "cpu", torch.float32)
    ids = torch.randint(config.vocab_size, (1, 7))
    torch.testing.assert_close(loaded(ids), stock(ids).logits)

    with (
        patch("loom.models.qwen3.model.require_training_gpu"),
        patch("huggingface_hub.snapshot_download", side_effect=AssertionError),
    ):
        model = build_model(
            "qwen3-4b",
            device="cpu",
            dtype=torch.float32,
            weights="pretrained",
            directory=str(tmp_path),
            max_lora_rank=4,
            num_adapters=2,
        )
    assert isinstance(model, Qwen3)
    assert model.base_model_name_or_path == str(tmp_path)
    assert not hasattr(model, "base_model_revision")
    torch.testing.assert_close(
        model.backbone.embed_tokens.weight, loaded.backbone.embed_tokens.weight
    )
    assert model.lm_head.weight is model.backbone.embed_tokens.weight
    assert len(model.lora_targets) == 7 * config.num_hidden_layers + 1
    optimizer = torch.optim.AdamW(model.parameters())
    AdapterSlot(model, 0).initialize(LoRAConfig(3), optimizer, seed=1)
    AdapterSlot(model, 1).initialize(LoRAConfig(2, train_attn=False), optimizer, seed=2)
    for name, param in model.named_parameters():
        if name.endswith("lora_B.weight"):
            torch.nn.init.normal_(param, std=0.01)

    expected = torch.cat(
        [
            model(doc, adapter_slots=torch.full_like(doc, i))
            for i, doc in enumerate(ids.split((3, 4), dim=1))
        ],
        dim=1,
    )
    expected.square().sum().backward()
    gradients = {
        name: p.grad for name, p in model.named_parameters() if p.requires_grad
    }
    model.zero_grad(set_to_none=True)
    model.configure_training(
        TrainingConfig(activation_checkpointing=ActivationCheckpointing.LAYER)
    )
    assert model.checkpointing is ActivationCheckpointing.LAYER
    actual = model(
        ids,
        adapter_slots=torch.tensor([[0, 0, 0, 1, 1, 1, 1]]),
        packed=PackedDocuments.from_lengths((3, 4), "cpu"),
    )
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    for name, grad in gradients.items():
        torch.testing.assert_close(model.get_parameter(name).grad, grad)


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
def test_fused_attention_matches_qwen3() -> None:
    from transformers import Qwen3Config

    from loom._testing import hf_lora_reference

    torch.manual_seed(43)
    config = Qwen3Config(
        hidden_size=2560,
        intermediate_size=512,
        head_dim=128,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=256,
        use_cache=False,
    )
    model = Qwen3(config, device="cuda", dtype=torch.bfloat16)
    model.attach_adapters((LoRAConfig(32, train_mlp=False, train_unembed=False),))
    for name, p in model.named_parameters():
        if name.endswith("lora_B.weight"):
            torch.nn.init.normal_(p, std=0.01)
        if "norm.weight" in name:
            torch.nn.init.normal_(p, mean=1, std=0.1)
    layer = model.backbone.layers[0]
    x = torch.randn(
        2,
        257,
        config.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    positions = torch.arange(x.size(1), device=x.device)[None, :]
    tables = model.backbone.rotary_emb(x, positions)
    dy = torch.randn_like(x)
    model.configure_training(TrainingConfig(activation_checkpointing=None))
    reference = hf_lora_reference(model).model
    ref = reference.layers[0]
    stock_tables = reference.rotary_emb(x, positions)
    torch.testing.assert_close(tables, stock_tables, atol=0, rtol=0)
    mask = x.new_full((x.size(1), x.size(1)), -torch.inf).triu(1)
    output, _ = ref.self_attn(
        ref.input_layernorm(x),
        position_embeddings=stock_tables,
        attention_mask=mask,
    )
    fused = layer.self_attn(layer.input_layernorm(x), tables, None, None)

    def gradients(
        output: torch.Tensor, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, ...]:
        params = (
            x,
            *(p for _, p in sorted(layer.named_parameters()) if p.requires_grad),
        )
        return output, *torch.autograd.grad(output, params, dy)

    expected = gradients(output, ref)
    actual = gradients(fused, layer)
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        # FA4 and stacked Q/K/V adjoints change the order of BF16 accumulation.
        tolerance = 0.01 if i == 0 else 0.015
        assert (a.float() - b.float()).norm() / b.float().norm() < tolerance


def test_bf16_qwen3_matches_stock_forward_and_gradients() -> None:
    from transformers import Qwen3Config

    from loom._testing import random_hf_model

    torch.manual_seed(305)
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=96,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        use_cache=False,
    )
    native = Qwen3(config, device="cpu", dtype=torch.bfloat16)
    reference = random_hf_model(config, "cpu", torch.bfloat16)
    for name, param in reference.named_parameters():
        if "norm.weight" in name:
            torch.nn.init.normal_(param, mean=1, std=0.1)
    native.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.randint(config.vocab_size, (2, 17))
    actual = native(ids)
    expected = reference(ids).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(expected)
    actual.backward(dy)
    expected.backward(dy)
    for name, param in reference.named_parameters():
        torch.testing.assert_close(
            native.get_parameter(name).grad, param.grad, atol=0, rtol=0, msg=name
        )


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
def test_layer_input_offload_preserves_gradients() -> None:
    from transformers import Qwen3Config

    from loom.activation_offload import _pinned_slab

    config = Qwen3Config(
        hidden_size=512,
        intermediate_size=1024,
        head_dim=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        use_cache=False,
    )
    model = Qwen3(config, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(config.vocab_size, (1, 1024), device="cuda")
    dy = torch.randn(1, 1024, config.vocab_size, device="cuda", dtype=torch.bfloat16)

    def run(
        policy: ActivationCheckpointing, offload: tuple[ActivationOffload, ...]
    ) -> tuple[torch.Tensor, ...]:
        model.configure_training(
            TrainingConfig(
                activation_checkpointing=policy,
                offload_activations=offload,
            )
        )
        with patch("loom.activation_offload._pinned_slab", wraps=_pinned_slab) as save:
            out = model(ids)
        assert save.call_count == (
            config.num_hidden_layers if ActivationOffload.LAYER in offload else 0
        )
        params = tuple(p for p in model.parameters() if p.requires_grad)
        return out, *torch.autograd.grad(out, params, dy)

    for policy in ActivationCheckpointing:
        reference = run(policy, ())
        actual = run(policy, (ActivationOffload.LAYER,))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
