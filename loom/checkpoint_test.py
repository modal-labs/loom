import json
from pathlib import Path

import pytest
import torch

from loom.checkpoint import load_adapter, save_adapter
from loom.models import build_model

safetensors = pytest.importorskip("safetensors.torch")
BASE = {"base_model_name_or_path": "fixtures/seeded-base", "revision": "initial"}


@pytest.mark.parametrize(
    "preset,filename",
    [
        ("tiny-dense", "adapter_model.safetensors"),
        ("gpt-oss-tiny", "loom_adapter.safetensors"),
    ],
)
def test_adapter_checkpoint_moves_between_slots_and_single_adapter_models(
    tmp_path: Path, preset: str, filename: str
) -> None:
    model = build_model(preset, lora_rank=2, num_adapters=3)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.normal_()
    source = tmp_path / "source"
    untouched = tmp_path / "untouched"
    save_adapter(model, source, adapter_slot=2, **BASE)
    save_adapter(model, untouched, adapter_slot=1, **BASE)
    load_adapter(model, source, adapter_slot=0, **BASE)
    single = build_model(preset, lora_rank=2)
    load_adapter(single, source, **BASE)
    for module, slot, expected in (
        (model, 0, source),
        (single, 0, source),
        (model, 1, untouched),
    ):
        exported = tmp_path / "export"
        save_adapter(module, exported, adapter_slot=slot, **BASE)
        actual = safetensors.load_file(exported / filename)
        reference = safetensors.load_file(expected / filename)
        assert actual.keys() == reference.keys()
        assert all(torch.equal(actual[k], reference[k]) for k in reference)
    for invalid in (-1, 3):
        with pytest.raises(ValueError, match="adapter_slot"):
            load_adapter(model, source, adapter_slot=invalid, **BASE)


def test_strict_restore_checks_all_tensors_before_copy(tmp_path: Path) -> None:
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


def test_adapter_logits_with_external_peft(tmp_path: Path) -> None:
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    torch.manual_seed(10)
    loom = build_model("gpt-oss-tiny", lora_rank=4, lora_scope="qv").eval()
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


def test_broad_adapter_matches_independently_merged_hf_model_and_round_trips(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(5)
    model = build_model("gpt-oss-tiny", lora_rank=3).eval()
    native = transformers.AutoModelForCausalLM.from_config(
        model.model.config, attn_implementation="eager"
    ).eval()
    # Merging into the native parameter layout checks interleaved gate/up ordering,
    # transpose direction and sharing of the hidden-side factors.
    with torch.no_grad():
        base = model.state_dict()
        native.load_state_dict({k: base[k] for k in native.state_dict()})
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.08)
        for i, layer in enumerate(model.model.layers):
            stock = native.model.layers[i]
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                adapter = getattr(layer.self_attn, name)
                getattr(stock.self_attn, name).weight.add_(
                    adapter.lora_B.weight @ adapter.lora_A.weight
                )
            bank = stock.mlp.experts
            factors = layer.mlp.experts.expert_lora
            bank.gate_up_proj[..., ::2].add_(
                (factors.gate_B @ factors.gate_A).transpose(1, 2)
            )
            bank.gate_up_proj[..., 1::2].add_(
                (factors.up_B @ factors.up_A).transpose(1, 2)
            )
            bank.down_proj.add_((factors.down_B @ factors.down_A).transpose(1, 2))
        ids = torch.tensor([[3, 4, 9, 11], [7, 3, 2, 2]])
        expected = native(ids).logits
        torch.testing.assert_close(model(ids), expected)

    save_adapter(model, tmp_path, **BASE)
    config = json.loads((tmp_path / "loom_adapter_config.json").read_text())
    assert config["expert_axis"]["down_proj"] == {"lora_A": 0, "lora_B": None}
    state = safetensors.load_file(tmp_path / "loom_adapter.safetensors")
    assert set(state) == {
        f"model.layers.{i}.{module}.lora_{factor}.weight"
        for i in range(2)
        for module in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.experts.gate_proj",
            "mlp.experts.up_proj",
            "mlp.experts.down_proj",
        )
        for factor in ("A", "B")
    }
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
        assert not torch.allclose(model(ids), expected)
        load_adapter(model, tmp_path, **BASE)
        torch.testing.assert_close(model(ids), expected)
    qv = build_model("gpt-oss-tiny", lora_rank=3, lora_scope="qv")
    with pytest.raises(ValueError, match="scope"):
        load_adapter(qv, tmp_path, **BASE)


def test_export_flexible_slots_and_restore_into_independent_gpt_oss_models(
    tmp_path: Path,
) -> None:
    configs = [
        {"rank": 3, "train_attn": False, "train_mlp": False},
        {"rank": 2, "train_attn": False, "train_unembed": False},
        {"rank": 4},
    ]
    torch.manual_seed(27)
    bank = build_model("gpt-oss-tiny", lora_adapters=configs)
    with torch.no_grad():
        for p in bank.parameters():
            if p.requires_grad:
                p.normal_(std=0.07)
    ids = torch.tensor([[8, 2, 5, 1]])
    for slot, cfg in enumerate(configs):
        torch.manual_seed(27)
        single = build_model("gpt-oss-tiny", lora_adapters=[cfg])
        directory = tmp_path / str(slot)
        save_adapter(bank, directory, adapter_slot=slot, **BASE)
        load_adapter(single, directory, **BASE)
        peft = slot == 0
        filename = "adapter_model.safetensors" if peft else "loom_adapter.safetensors"
        tensors = safetensors.load_file(directory / filename)
        assert all(t.numel() > 0 for t in tensors.values())
        assert all("extra_adapters" not in key for key in tensors)
        if peft:
            assert tensors.keys() == {
                f"base_model.model.lm_head.lora_{f}.weight" for f in "AB"
            }
        elif slot == 1:
            assert len(tensors) == 12
            assert all(".mlp.experts." in key for key in tensors)
        else:
            assert len(tensors) == 30
            assert tensors["lm_head.lora_A.weight"].size(0) == 4
        torch.testing.assert_close(
            bank(ids, adapter_slots=torch.full_like(ids, slot)), single(ids)
        )
        if slot:
            with pytest.raises(ValueError, match="scope"):
                load_adapter(bank, directory, adapter_slot=0, **BASE)


def test_dense_scope_export_selects_exact_mlp_modules(tmp_path: Path) -> None:
    # Numeric leaves also name decoder/expert ModuleList entries in these presets.
    for preset in ("tiny-dense", "tiny-moe"):
        model = build_model(
            preset,
            lora_adapters=[{"rank": 2, "train_attn": False, "train_unembed": False}],
        )
        path = tmp_path / preset
        save_adapter(model, path, **BASE)
        targets = json.loads((path / "adapter_config.json").read_text())[
            "target_modules"
        ]
        matched = {
            name
            for name, _ in model.named_modules()
            if name in targets or any(name.endswith("." + t) for t in targets)
        }
        from loom.layers import LoRALinear

        actual = {
            name
            for name, layer in model.named_modules()
            if isinstance(layer, LoRALinear)
        }
        assert matched == actual


def test_peft_loads_flexible_attention_and_unembedding_without_expert_slot(
    tmp_path: Path,
) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = build_model(
        "gpt-oss-tiny",
        lora_adapters=[
            {"rank": 2, "train_mlp": False},
            {"rank": 4, "train_attn": False, "train_unembed": False},
        ],
    ).eval()
    native = AutoModelForCausalLM.from_config(
        model.model.config, attn_implementation="eager"
    ).eval()
    native.load_state_dict({k: model.state_dict()[k] for k in native.state_dict()})
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.07)
    save_adapter(model, tmp_path, adapter_slot=0, **BASE)
    loaded = PeftModel.from_pretrained(native, tmp_path).eval()
    ids = torch.tensor([[4, 3, 2, 9]])
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(ids).logits, model(ids, adapter_slots=torch.zeros_like(ids))
        )
