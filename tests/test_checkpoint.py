import json

import pytest
import torch

from loom.checkpoint import load_adapter, save_adapter
from loom.models import build_model


safetensors = pytest.importorskip("safetensors.torch")
BASE = {"base_model_name_or_path": "fixtures/seeded-base", "revision": "initial"}


def test_strict_restore_checks_all_tensors_before_copy(tmp_path):
    model = build_model("tiny-dense", lora_rank=2)
    path = tmp_path / "adapter"
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        save_adapter(model, path)
    save_adapter(model, path, **BASE)
    save_adapter(model, path, **BASE)
    model.base_model_name_or_path = BASE["base_model_name_or_path"]
    model.base_model_revision = BASE["revision"]
    load_adapter(model, path)  # pinned models recover their expected identity directly
    for mismatch in (
        {"revision": "old"},
        {"base_model_name_or_path": "different-base"},
    ):
        with pytest.raises(ValueError, match=next(iter(mismatch))):
            load_adapter(model, path, **(BASE | mismatch))
    config_file = path / "adapter_config.json"
    config = json.loads(config_file.read_text())
    for key, value in (
        ("r", 3),
        ("lora_alpha", 4),
        ("target_modules", ["v_proj"]),
        ("use_rslora", True),
    ):
        config_file.write_text(json.dumps(config | {key: value}))
        with pytest.raises(ValueError, match=key):
            load_adapter(model, path, **BASE)
    config_file.write_text(json.dumps(config))

    weights_file = path / "adapter_model.safetensors"
    state = safetensors.load_file(weights_file)
    safetensors.save_file(dict(list(state.items())[1:]), weights_file)
    with pytest.raises(ValueError, match="keys"):
        load_adapter(model, path)
    # The last tensor has invalid shape. Earlier tensors must retain their values.
    broken = {k: torch.ones_like(v) for k, v in state.items()}
    key = next(reversed(broken))
    broken[key] = broken[key].flatten()
    safetensors.save_file(broken, weights_file)
    with pytest.raises(ValueError, match="tensor"):
        load_adapter(model, path, **BASE)
    for path, param in model.named_parameters():
        if ".lora_" in path:
            torch.testing.assert_close(param, state[f"base_model.model.{path}"])


def test_adapter_logits_with_external_peft(tmp_path):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    torch.manual_seed(10)
    loom = build_model("gpt-oss-tiny", lora_rank=4).eval()
    hf = AutoModelForCausalLM.from_config(
        loom.model.config, attn_implementation="eager"
    ).eval()
    base_state = {k: v for k, v in loom.state_dict().items() if ".lora_" not in k}
    hf.load_state_dict(base_state, strict=True)

    ids = torch.tensor([[2, 7, 4], [1, 4, 6]])
    with torch.no_grad():
        original = hf(ids).logits
        for path, param in loom.named_parameters():
            if ".lora_B." in path:
                param.normal_(std=0.15)
        expected = loom(ids)
    assert not torch.allclose(expected, original)

    path = tmp_path / "export"
    save_adapter(loom, path, **BASE)
    keys = set(safetensors.load_file(path / "adapter_model.safetensors"))
    assert keys == {
        f"base_model.model.model.layers.{i}.self_attn.{proj}.lora_{letter}.weight"
        for i in range(2)
        for proj in ("q_proj", "v_proj")
        for letter in ("A", "B")
    }
    peft_model = peft.PeftModel.from_pretrained(hf, path).eval()
    with torch.no_grad():
        torch.testing.assert_close(peft_model(ids).logits, expected)
    # Save through PEFT, then read its native files back into an existing Loom model.
    native = tmp_path / "peft"
    peft_model.save_pretrained(native, save_embedding_layers=False)
    with torch.no_grad():
        for key, param in loom.named_parameters():
            if ".lora_" in key:
                param.zero_()
        torch.testing.assert_close(loom(ids), original)
    load_adapter(loom, native, **BASE)
    with torch.no_grad():
        torch.testing.assert_close(loom(ids), expected)
