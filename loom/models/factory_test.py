import pytest
import torch

from loom.models import build_model


@pytest.mark.parametrize(
    "name", ["tiny-dense", "tiny-moe", "gpt-oss-tiny", "deepseek-v3-tiny"]
)
def test_lora_update_and_causal_chunked_head(name: str) -> None:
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

    def adapter_name(path: str) -> bool:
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


def test_pretrained_weights_validation() -> None:
    with pytest.raises(ValueError, match="only available for gpt-oss-20b"):
        build_model("deepseek-v3-tiny", weights="pretrained")
    with pytest.raises(ValueError, match="random or pretrained"):
        build_model("gpt-oss-20b", weights="typo")


def test_custom_factory_api_and_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import sys
    from types import ModuleType

    from loom import bench

    external = ModuleType("weight_test_model")

    def build(
        *, device: torch.device | str, dtype: torch.dtype, weights: str = "random"
    ) -> torch.nn.Module:
        model = torch.nn.Sequential(
            torch.nn.Embedding(3, 3, device=device, dtype=dtype),
            torch.nn.Linear(3, 3, device=device, dtype=dtype),
        )
        model.calibration = torch.nn.Parameter(
            torch.ones((), device=device, dtype=torch.float64), requires_grad=False
        )
        model.vocab_size = 3
        model.lora_targets = ("1",)
        model.loaded_weights = weights
        return model

    external.build = build
    external.random_only = lambda *, device, dtype: build(device=device, dtype=dtype)
    monkeypatch.setitem(sys.modules, external.__name__, external)
    model = build_model(
        "weight_test_model:build",
        weights="pretrained",
        dtype=torch.float64,
        lora_rank=1,
    )
    assert model[0].weight.dtype == torch.float64
    assert model[0].weight.device.type == "cpu"
    assert model.loaded_weights == "pretrained"
    assert len([p for p in model.parameters() if p.requires_grad]) == 2
    with pytest.raises(ValueError, match="accept a weights keyword"):
        build_model("weight_test_model:random_only", weights="pretrained")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            *"--model weight_test_model:random_only --device cpu".split(),
            *"--steps 1 --warmup 0 --microbatches 1 --seq-len 4".split(),
        ],
    )
    bench.main()
    report = json.loads(capsys.readouterr().out)
    assert report["steps"][0]["target_tokens"] == 3
    assert report["transformers"] is None
    assert report["numerics"] is None
    assert "float64" in report["numerics_unavailable_reason"]
