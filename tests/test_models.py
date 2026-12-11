import pytest
import torch

from loom.models import build_model


@pytest.mark.parametrize(
    "name", ["tiny-dense", "tiny-moe", "gpt-oss-tiny", "deepseek-v3-tiny"]
)
def test_lora_update_and_causal_chunked_head(name):
    if not name.startswith("tiny-"):
        pytest.importorskip("transformers")
    torch.manual_seed(9)
    model = build_model(name, lora_rank=4)
    ids = torch.randint(model.vocab_size, (2, 7))
    logits = model(ids)
    changed = ids.clone()
    changed[:, 4:] = 0
    torch.testing.assert_close(model(changed)[:, :4], logits[:, :4])

    logprobs = model(ids, head_chunk_size=3)
    expected = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(logprobs, expected)
    (-logprobs.mean()).backward()

    def adapter_name(path):
        return ".lora_" in path or ".expert_lora." in path

    adapters = [p for path, p in model.named_parameters() if adapter_name(path)]
    frozen = [p for path, p in model.named_parameters() if not adapter_name(path)]
    assert all(not p.requires_grad and p.grad is None for p in frozen)
    assert (
        len(adapters) == 2 * len(model.lora_targets) * 2
    )  # two blocks, A/B per target
    assert all(p.grad is not None and p.grad.isfinite().all() for p in adapters)
    torch.optim.AdamW(adapters, lr=0.01).step()
    assert not torch.equal(logits, model(ids))


def test_empty_experts_get_zero_gradients_and_routing_histogram():
    model = build_model("tiny-moe")
    # One token routes to two of the four experts. Empty experts must still
    # participate in gradient reduction when another rank has tokens for them.
    ids = torch.tensor([[7]])
    counts = model.expert_row_counts(ids)
    assert counts.shape == (2, 4)
    assert torch.equal(counts.sum(dim=1), torch.tensor([2, 2]))
    model(ids).sum().backward()
    for layer, layer_counts in zip(model.layers, counts, strict=True):
        for expert, count in zip(layer.mlp.experts, layer_counts, strict=True):
            for parameter in expert.parameters():
                assert parameter.grad is not None
                if count == 0:
                    assert torch.count_nonzero(parameter.grad) == 0


def test_gpt_oss_20b_dimensions_without_allocating_weights():
    pytest.importorskip("transformers")
    model = build_model("gpt-oss-20b", device="meta", dtype=torch.bfloat16)
    assert sum(p.numel() for p in model.parameters()) == 20_914_757_184
    assert all(
        p.dtype == torch.bfloat16 and p.device.type == "meta"
        for p in model.parameters()
    )
    config = model.backbone.config
    assert (config.num_local_experts, config.num_experts_per_tok) == (32, 4)
    assert config.layer_types == ["sliding_attention", "full_attention"] * 12
    assert config.sliding_window == 128


def test_20b_rank_64_adapter_counts_and_frozen_base():
    pytest.importorskip("transformers")
    model = build_model(
        "gpt-oss-20b", device="meta", dtype=torch.bfloat16, lora_rank=64
    )
    assert model.lora_scope == "all"
    trainables = {name: p for name, p in model.named_parameters() if p.requires_grad}
    expert = sum(p.numel() for n, p in trainables.items() if ".expert_lora." in n)
    attention = sum(p.numel() for n, p in trainables.items() if ".self_attn." in n)
    assert (expert, attention) == (437_944_320, 31_850_496)
    assert sum(p.numel() for p in trainables.values()) == 469_794_816
    assert all(p.dtype == torch.float32 for p in trainables.values())


def test_deepseek_v3_routed_and_shared_gradients():
    pytest.importorskip("transformers")
    torch.manual_seed(13)
    model = build_model("deepseek-v3-tiny")
    assert model.ddp_find_unused_parameters
    ids = torch.tensor([[2, 3]])
    counts = model.expert_row_counts(ids)
    assert counts.shape == (1, 8)
    assert counts.sum() == 4  # excludes the shared expert
    model(ids).sum().backward()
    dense, routed = (layer.mlp for layer in model.backbone.layers)
    assert torch.count_nonzero(dense.up_proj.weight.grad)
    assert torch.count_nonzero(routed.gate.weight.grad)
    assert torch.count_nonzero(routed.shared_experts.up_proj.weight.grad)
    for expert, count in zip(routed.experts, counts[0], strict=True):
        if count:
            assert torch.count_nonzero(expert.up_proj.weight.grad)
        else:
            assert expert.up_proj.weight.grad is None


def test_pretrained_weights_validation():
    with pytest.raises(ValueError, match="only available for gpt-oss-20b"):
        build_model("deepseek-v3-tiny", weights="pretrained")
    with pytest.raises(ValueError, match="random or pretrained"):
        build_model("gpt-oss-20b", weights="typo")


def test_pretrained_python_api_preserves_bf16_default_and_forwards_packed_request(
    monkeypatch,
):
    transformers = pytest.importorskip("transformers")
    from loom.models import gpt_oss_checkpoint
    from loom.models.gpt_oss import gpt_oss_config

    formats = []

    def load_small_model(device, dtype, *, expert_weights):
        formats.append(expert_weights)
        with torch.device(device):
            return transformers.AutoModelForCausalLM.from_config(
                gpt_oss_config("gpt-oss-tiny"), dtype=dtype
            )

    monkeypatch.setattr(gpt_oss_checkpoint, "load_pretrained", load_small_model)
    for options in ({}, {"expert_weights": "mxfp4"}):
        build_model(
            "gpt-oss-20b",
            device="meta",
            dtype=torch.bfloat16,
            lora_rank=2,
            weights="pretrained",
            **options,
        )
    assert formats == ["bf16", "mxfp4"]


def test_native_external_factory_without_optional_packages(tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    from textwrap import dedent

    (tmp_path / "external_model.py").write_text(
        dedent("""
        import torch
        from torch import nn

        def build(*, device, dtype):
            # No Loom base class or model library is required.
            model = nn.Embedding(7, 7, device=device, dtype=dtype)
            model.calibration = nn.Parameter(
                torch.ones((), dtype=torch.float64, device=device), requires_grad=False
            )
            model.vocab_size = 7
            return model
    """)
    )
    code = dedent("""
        import sys
        sys.modules["transformers"] = None
        sys.modules["accelerate"] = None
        import torch
        from loom.models import build_model
        from loom.bench import main

        model = build_model("external_model:build", dtype=torch.float64)
        assert model.weight.dtype == torch.float64
        assert model.weight.device.type == "cpu"
        sys.argv[1:] = ["--model", "external_model:build", "--device", "cpu", "--warmup", "0",
                        "--steps", "1", "--microbatches", "1", "--seq-len", "4"]
        main()
        assert build_model("tiny-moe").vocab_size == 512
        assert "loom.models.gpt_oss" not in sys.modules
        assert "loom.models.deepseek_v3" not in sys.modules
        assert "loom.models.transformers" not in sys.modules
        assert "loom.models.gpt_oss_checkpoint" not in sys.modules
    """)
    paths = [
        str(tmp_path),
        str(Path(__file__).resolve().parents[1]),
        os.getenv("PYTHONPATH", ""),
    ]
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(completed.stdout)
    assert report["steps"][0]["target_tokens"] == 3
    assert report["transformers"] is None
    assert report["numerics"] is None
    assert "float64" in report["numerics_unavailable_reason"]


def test_custom_factory_options(monkeypatch):
    import sys
    from types import ModuleType

    external = ModuleType("weight_test_model")

    def build(*, device, dtype, weights="random"):
        model = torch.nn.Sequential(
            torch.nn.Embedding(3, 3, device=device, dtype=dtype),
            torch.nn.Linear(3, 3, device=device, dtype=dtype),
        )
        model.vocab_size = 3
        model.lora_targets = ("1",)
        model.loaded_weights = weights
        return model

    external.build = build
    external.random_only = lambda *, device, dtype: build(device=device, dtype=dtype)
    monkeypatch.setitem(sys.modules, external.__name__, external)
    model = build_model("weight_test_model:build", weights="pretrained", lora_rank=1)
    assert model.loaded_weights == "pretrained"
    assert len([p for p in model.parameters() if p.requires_grad]) == 2
    with pytest.raises(ValueError, match="accept a weights keyword"):
        build_model("weight_test_model:random_only", weights="pretrained")


def test_bf16_pytorch_checkpoint_roundtrip_with_stock_gpt_oss(tmp_path):
    transformers = pytest.importorskip("transformers")
    loom = build_model("gpt-oss-tiny", dtype=torch.bfloat16)
    stock = transformers.AutoModelForCausalLM.from_config(
        loom.backbone.config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    path = tmp_path / "model.pt"
    torch.save(stock.state_dict(), path)
    loom.load_state_dict(torch.load(path, weights_only=True), strict=True)
    assert set(loom.state_dict()) == set(stock.state_dict())
    ids = torch.tensor([[12, 4, 3, 8]])
    actual = loom(ids)
    expected = stock(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().mean().backward()
    expected.float().mean().backward()
    for name, param in stock.named_parameters():
        torch.testing.assert_close(
            loom.get_parameter(name).grad, param.grad, rtol=0, atol=0
        )

    torch.optim.SGD(loom.parameters(), lr=0.5).step()
    torch.save(loom.state_dict(), path)
    stock.load_state_dict(torch.load(path, weights_only=True), strict=True)
    torch.testing.assert_close(loom(ids), stock(ids).logits, rtol=0, atol=0)


def test_lora_base_keys_and_gradients_match_merged_reference():
    transformers = pytest.importorskip("transformers")
    from loom.layers import LoRALinear

    torch.manual_seed(11)
    adapted = build_model("gpt-oss-tiny", lora_rank=2, lora_scope="qv")
    stock = transformers.AutoModelForCausalLM.from_config(
        adapted.backbone.config, attn_implementation="eager"
    )
    original = stock.state_dict()
    keys = set(adapted.state_dict())
    adapters = {k for k in keys if ".lora_A.weight" in k or ".lora_B.weight" in k}
    assert keys - adapters == set(original)
    mismatch = adapted.load_state_dict(original, strict=False)
    assert set(mismatch.missing_keys) == adapters
    assert not mismatch.unexpected_keys
    for name, tensor in original.items():
        torch.testing.assert_close(adapted.state_dict()[name], tensor, rtol=0, atol=0)

    layers = [(k, v) for k, v in adapted.named_modules() if isinstance(v, LoRALinear)]
    with torch.no_grad():
        for name, layer in layers:
            layer.lora_B.weight.normal_(std=0.01)
            combined = layer.lora_B.weight @ layer.lora_A.weight
            stock.get_parameter(f"{name}.weight").add_(combined)
    ids = torch.tensor([[5, 8, 1, 29], [9, 3, 11, 2]])
    actual = adapted(ids)
    expected = stock(ids).logits
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, layer in layers:
        grad = stock.get_parameter(f"{name}.weight").grad
        torch.testing.assert_close(
            layer.lora_A.weight.grad, layer.lora_B.weight.T @ grad
        )
        torch.testing.assert_close(
            layer.lora_B.weight.grad, grad @ layer.lora_A.weight.T
        )
        assert layer.weight.grad is None
        assert layer.bias.grad is None


def test_lora_rejects_linear_with_custom_forward_before_freezing():
    from loom.layers import attach_lora

    class ScaledLinear(torch.nn.Linear):
        def forward(self, x):
            return 2 * super().forward(x)

    model = torch.nn.Sequential(ScaledLinear(3, 4))
    model.lora_targets = ("0",)
    with pytest.raises(ValueError, match="plain nn.Linear"):
        attach_lora(model, rank=1)
    assert isinstance(model[0], ScaledLinear)
    assert model[0].weight.requires_grad
