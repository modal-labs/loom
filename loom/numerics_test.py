import json
import math
import sys
from pathlib import Path

import pytest
import torch

from loom import DType, Parallelism, ParameterNumerics
from loom.engine import Microbatch, train_step
from loom.models import build_model


def test_public_dtypes_and_policy_json_roundtrip() -> None:
    for native in (torch.float32, torch.float16, torch.bfloat16):
        assert DType.from_torch(native).as_torch() == native
        assert not DType.from_torch(native).is_block_scaled
    for packed in (DType.MXFP8, DType.MXFP4, DType.NVFP4):
        assert packed.is_block_scaled
        with pytest.raises(ValueError, match="block-scaled"):
            packed.as_torch()
    with pytest.raises(ValueError):
        DType.from_torch(torch.uint8)

    policy = ParameterNumerics(
        storage=DType.MXFP4,
        forward=DType.BF16,
        backward=DType.FP16,
        master=DType.FP32,
        gradient=DType.FP32,
        forward_all_gather=DType.MXFP4,
        backward_all_to_all=DType.BF16,
        gradient_reduce_scatter=DType.FP32,
    )
    wire = json.loads(json.dumps(policy.to_dict()))
    assert wire["storage"] == "mxfp4" and wire["gradient_all_reduce"] is None
    assert ParameterNumerics.from_dict(wire) == policy


@pytest.mark.parametrize(
    "malformed",
    [
        [],
        {"unknown_field": "fp32"},
        {"storage": None},
        {"forward": "guessed"},
        {"master": "fp16"},
        {"gradient": None, "gradient_all_reduce": "bf16"},
    ],
)
def test_malformed_parameter_policy(
    malformed: list[object] | dict[str, str | None],
) -> None:
    with pytest.raises(ValueError):
        ParameterNumerics.from_dict(malformed)


@pytest.mark.parametrize("document", ["[42]", "{"])
def test_cli_rejects_malformed_policy_file(
    document: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from loom.bench import parse_args

    path = tmp_path / "bad.json"
    path.write_text(document)
    monkeypatch.setattr(sys, "argv", ["loom.bench", "--numerics", str(path)])
    with pytest.raises(SystemExit) as rejected:
        parse_args()
    assert rejected.value.code == 2 and "--numerics:" in capsys.readouterr().err


def test_cli_policy_report_can_rebuild_trainable_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from loom import bench

    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps({"*.q_proj.lora_A.weight": {"forward": "bf16", "backward": "bf16"}})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            *"--model tiny-dense --device cpu --dtype fp32 --lora-rank 3".split(),
            *"--microbatches 1 --seq-len 5 --warmup 0 --steps 1".split(),
            "--numerics",
            str(config),
        ],
    )
    bench.main()
    report = json.loads(capsys.readouterr().out)
    step = report["steps"][0]
    assert (
        step["target_tokens"] == 4
        and math.isfinite(step["loss"])
        and step["grad_norm"] > 0
    )

    # Replay the complete per-parameter data emitted by the CLI, not the original glob.
    resolved = report["numerics"]
    query = "layers.0.attn.q_proj"
    for projection in ("lora_A", "lora_B"):
        data = resolved[f"{query}.{projection}.weight"]
        assert ParameterNumerics.from_dict(data).to_dict() == data
        assert (
            data["forward"]
            == data["backward"]
            == ("bf16" if projection == "lora_A" else "fp32")
        )
        assert data["storage"] == data["master"] == data["gradient"] == "fp32"

    model = build_model(
        "tiny-dense", lora_rank=3, numerics=resolved, parallelism=Parallelism()
    )
    layer = model.get_submodule(query)
    assert layer.compute_dtypes.get("lora_A") == torch.bfloat16
    with torch.no_grad():
        layer.lora_B.weight.normal_(
            std=0.1
        )  # Expose the input-factor gradient on this step.
    before = layer.lora_A.weight.detach().clone()
    batch = Microbatch(torch.tensor([[6, 4, 7, 3, 2]]))
    train_step(model, torch.optim.SGD(model.parameters(), lr=0.1), [batch])
    assert layer.lora_A.weight.grad.dtype == torch.float32
    assert not torch.equal(layer.lora_A.weight, before) and layer.weight.grad is None
