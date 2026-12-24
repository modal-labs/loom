from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.models.glm5.checkpoint import Glm5Config
from loom.models.glm5.loader import load_weights
from loom.models.glm5.model import Glm5
from loom.numerics import DType

_LAYER = "model.language_model.layers.0."
_INDEX = _LAYER + "self_attn.indexer.wq_b.weight"
_KEY = _LAYER + "self_attn.indexer.wk.weight"
_ABSORBED = _LAYER + "self_attn.kv_b_proj.weight"
_EXPERT = _LAYER + "mlp.experts.2.gate_proj.weight"


@pytest.fixture
def loop_checkpoint() -> tuple[Glm5, dict[str, Tensor]]:
    c = Glm5Config(
        loop_prelude_layers=0,
        loop_layers=1,
        loop_cycles=2,
        loop_swa_window=128,
        native_mxfp8=True,
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        q_lora_rank=64,
        kv_lora_rank=128,
        num_attention_heads=2,
        index_n_heads=2,
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            model = Glm5(c, (2, 4)).requires_grad_(False)
    finally:
        torch.set_default_dtype(previous)
    tensors = {
        name: torch.zeros(p.shape, dtype=p.dtype)
        for name, p in model.named_parameters()
        if ".experts." not in name and not name.startswith("loop_region_gate_")
    }
    for i in (0, 1):
        tensors[f"loop_region_gate_1_{i}.weight"] = torch.full(
            (1, 128), i + 1, dtype=torch.bfloat16
        )
        tensors[f"loop_region_gate_1_{i}.bias"] = torch.tensor(
            [3 + i], dtype=torch.bfloat16
        )
    for name in (_INDEX, _KEY, _ABSORBED, _LAYER + "mlp.shared_experts.up_proj.weight"):
        shape = tensors[name].shape
        tensors[name] = torch.full(shape, -1.5).to(torch.float8_e4m3fn)
        tensors[name + "_scale_inv"] = torch.tensor(
            [126, 127, 128, 129][: shape[1] // 32], dtype=torch.uint8
        ).repeat(shape[0], 1)
    tensors[_ABSORBED + "_scale_inv"][1, 0] = 0
    for e in (2, 3):
        for i, proj in enumerate(("gate", "up", "down")):
            name = _LAYER + f"mlp.experts.{e}.{proj}_proj.weight"
            n, k = (128, 64) if proj == "down" else (64, 128)
            tensors[name] = torch.full((n, k), e + i).to(torch.float8_e4m3fn)
            tensors[name + "_scale_inv"] = torch.full(
                (n, k // 32), 120 + e + i, dtype=torch.uint8
            )
    return model, tensors


def _load(model: Glm5, tensors: dict[str, Tensor], path: Path) -> None:
    file = "model.safetensors"
    save_file(tensors, path / file)
    index = dict.fromkeys(tensors, file)
    index[_LAYER + "mlp.experts.0.gate_proj.weight"] = "remote.safetensors"
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    load_weights(model, path, torch.device("cpu"))


def test_local_mxfp8_weights(
    loop_checkpoint: tuple[Glm5, dict[str, Tensor]], tmp_path: Path
) -> None:
    model, tensors = loop_checkpoint
    _load(model, tensors, tmp_path)
    params = dict(model.named_parameters())
    for name in (_INDEX, _LAYER + "mlp.shared_experts.up_proj.weight"):
        packed = params[name]
        assert isinstance(packed, BlockScaledTensor)
        assert packed.format == DType.MXFP8
        assert torch.equal(
            packed.blocks.view(torch.uint8), tensors[name].view(torch.uint8)
        )
        assert torch.equal(packed.scales, tensors[name + "_scale_inv"])
    assert params[_KEY][0, ::32].tolist() == [-0.75, -1.5, -3, -6]
    assert params[_ABSORBED][0, ::32].tolist() == [-0.75, -1.5, -3, -6]
    assert params[_ABSORBED][1, 0].item() == -1.5 * 2**-127
    assert params[_LAYER + "mlp.gate.e_score_correction_bias"].dtype == torch.float32
    for i in (0, 1):
        prefix = f"loop_region_gate_1_{i}."
        assert params[prefix + "weight"][0, 0] == i + 1
        assert params[prefix + "bias"].item() == i + 3
    (bank,) = model.expert_banks()
    gate_up, down = bank.gate_up_proj, bank.down_proj
    assert isinstance(gate_up, BlockScaledTensor)
    assert isinstance(down, BlockScaledTensor)
    for weight in (gate_up, down):
        assert weight.format == DType.MXFP8 and not weight.requires_grad
        assert weight.storage_bytes == weight.numel() * 33 // 32
    assert gate_up.blocks[:, :4, 0].float().tolist() == [[2, 3, 2, 3], [3, 4, 3, 4]]
    assert gate_up.scales[:, :4, 0].tolist() == [
        [122, 123, 122, 123],
        [123, 124, 123, 124],
    ]
    assert down.blocks[:, 0, 0].float().tolist() == [4, 5]
    assert down.scales[:, 0, 0].tolist() == [124, 125]


@pytest.mark.parametrize("key", [_INDEX, _EXPERT, _ABSORBED, _KEY])
@pytest.mark.parametrize("error", ["missing", "shape", "dtype", "nan", "unquantized"])
def test_invalid_mxfp8_scale(
    loop_checkpoint: tuple[Glm5, dict[str, Tensor]],
    tmp_path: Path,
    key: str,
    error: str,
) -> None:
    model, tensors = loop_checkpoint
    name = key + "_scale_inv"
    if error == "missing":
        del tensors[name]
    elif error == "shape":
        tensors[name] = torch.ones(1, 1, dtype=torch.uint8)
    elif error == "dtype":
        tensors[name] = tensors[name].float()
    elif error == "nan":
        tensors[name][-1, -1] = 255
    else:
        tensors[key] = tensors[key].bfloat16()
    with pytest.raises(ValueError, match=key):
        _load(model, tensors, tmp_path)
