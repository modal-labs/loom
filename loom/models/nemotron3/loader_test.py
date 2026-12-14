from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loom.layers.lora_config import LoRAConfig

from .checkpoint import PRESETS, Nemotron3Config
from .loader import _destinations, build_nemotron3, load_weights
from .model import Nemotron3


@pytest.mark.parametrize(
    ("preset", "digest"),
    [
        (
            "nemotron3-nano-4b",
            "9b7ca2e0cdebc70b244d76bfeba7146a89056662bcd5aa3be0090e2ec505e889",
        ),
        (
            "nemotron3-nano-30b-a3b",
            "e2ac2c4a67cb7548c0748e908df499e61b387a71e95c4d8ca1d5fa56ebfe7b9b",
        ),
        (
            "nemotron3-super-120b-a12b",
            "9eb6c9c52cf8cf751a295a5922f019717f3235a0fbfb759247ac45dc3866ff6e",
        ),
        (
            "nemotron3-ultra-550b-a55b",
            "e9425ab010181358062e2227b56e611c6b962731bac0823450505c458b2d77cf",
        ),
    ],
)
def test_pinned_checkpoint_names_and_shapes(preset: str, digest: str) -> None:
    # Oracle: the {key: shape} pairs in every safetensors header at the pinned
    # revision, excluding NVIDIA's separate auxiliary mtp.* prediction module.
    model = build_nemotron3(
        PRESETS[preset], torch.device("meta"), torch.bfloat16, "pretrained", None
    )
    tensors, remote = _destinations(model)
    assert not remote
    shapes = {name: t.shape for name, t in tensors.items()}
    serialized = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(serialized).hexdigest() == digest


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    ("stage_dense", "target"),
    [(False, "cpu"), (True, "cpu"), pytest.param(True, "cuda", marks=pytest.mark.gpu)],
)
def test_stream_local_experts_and_fp32_state(
    tmp_path: Path, indexed: bool, stage_dense: bool, target: str
) -> None:
    device = torch.device(target)
    c = Nemotron3Config(
        layers_block_type=("mamba", "moe"),
        hidden_size=32,
        intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        mamba_num_heads=4,
        head_dim=8,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=2,
        vocab_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        moe_shared_expert_intermediate_size=48,
        moe_latent_size=16,
    )
    with torch.device("meta"):
        model = Nemotron3(c, (2, 4)).requires_grad_(False)
    tensors = {
        name: torch.ones(t.shape, dtype=torch.bfloat16)
        for name, t in model.state_dict().items()
        if ".experts." not in name
    }
    mixer = "backbone.layers.1.mixer"
    bias = f"{mixer}.gate.e_score_correction_bias"
    tensors[bias] = torch.tensor([1.0001, 1.0002, 1.0003, 1.0004])
    tensors["backbone.layers.0.mixer.A_log"] = torch.full((4,), 2.0001)
    up = {}
    for e in (2, 3):
        prefix = f"{mixer}.experts.{e}"
        up[prefix + ".up_proj.weight"] = torch.full(
            (24, 16), 10 + e, dtype=torch.bfloat16
        )
        tensors[prefix + ".down_proj.weight"] = torch.full(
            (16, 24), 20 + e, dtype=torch.bfloat16
        )
    # Other EP owners and the optional MTP head need no local storage.
    unread = {
        f"{mixer}.experts.0.up_proj.weight": torch.ones(24, 16),
        "mtp.layers.0.eh_proj.weight": torch.ones(32, 64),
    }

    def write(extra: dict[str, torch.Tensor]) -> None:
        if not indexed:
            save_file(tensors | up | extra, tmp_path / "model.safetensors")
            return
        index = dict.fromkeys(tensors, "decoder.safetensors")
        index |= dict.fromkeys(up, "up.safetensors")
        index |= dict.fromkeys(extra, "remote.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        save_file(tensors, tmp_path / "decoder.safetensors")
        save_file(up, tmp_path / "up.safetensors")

    # A tensor that the decoder would silently ignore is a layout change.
    write(unread | {"backbone.layers.0.mixer.dt_proj.weight": torch.ones(4)})
    with pytest.raises(ValueError, match="Unexpected Nemotron tensors.*dt_proj"):
        load_weights(model, tmp_path, device, stage_dense=stage_dense)
    write(unread)
    load_weights(model, tmp_path, device, stage_dense=stage_dense)
    weights = model.state_dict()
    torch.testing.assert_close(weights[bias].cpu(), tensors[bias], rtol=0, atol=0)
    decay = "backbone.layers.0.mixer.A_log"
    torch.testing.assert_close(weights[decay].cpu(), tensors[decay], rtol=0, atol=0)
    assert weights[f"{mixer}.experts.up_proj"][:, 0, 0].tolist() == [12, 13]
    assert weights[f"{mixer}.experts.down_proj"][:, 0, 0].tolist() == [22, 23]
    assert weights[decay].device.type == ("cpu" if stage_dense else target)
    assert weights[f"{mixer}.experts.up_proj"].device.type == target
    assert weights["backbone.embeddings.weight"].device.type == target
    model.attach_adapters((LoRAConfig(2), LoRAConfig(3)))
    assert all(p.device.type == target for p in model.parameters() if p.requires_grad)
