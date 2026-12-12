import json
import sys

import pytest
import torch

from loom import bench
from loom.parallelism import Parallelism


def test_expert_mesh_overlays_dense_ranks() -> None:
    mesh = Parallelism(dp=2, fsdp=4, ep=8, cp=2)
    assert mesh.world_size == 16
    assert Parallelism.from_dict(json.loads(json.dumps(mesh.to_dict()))) == mesh
    with pytest.raises(ValueError, match="must divide dense world size"):
        Parallelism(dp=2, fsdp=4, ep=3)


def test_legacy_report_config() -> None:
    legacy = {"dp_replicas": 2, "fsdp": 1, "ep": 1, "cp": 1, "pp": 1, "tp": 1}
    config = Parallelism.from_dict(legacy)
    assert config == Parallelism(dp=2)
    assert config.to_dict() == {"dp": 2, "fsdp": 1, "ep": 1, "cp": 1}
    assert Parallelism.from_dict({"dp": 2, **legacy}) == config
    with pytest.raises(ValueError, match="disagree"):
        Parallelism.from_dict({"dp": 3, **legacy})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dp", True),
        ("fsdp", 0),
        ("ep", -1),
        ("cp", 2.0),
        ("dp_replicas", True),
        ("dp_replicas", "2"),
        ("dp_replicas", 0),
    ],
)
def test_degrees_are_strict_positive_integers(
    field: str, value: int | str | float
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Parallelism.from_dict({field: value})


@pytest.mark.parametrize("config", [{"pp": 2}, {"tp": True}, {"fspd": 1}])
def test_unrecognized_layout(config: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        Parallelism.from_dict(config)


def test_default_dp_follows_torchrun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", ["bench"])
    assert bench.parse_args().parallelism == Parallelism(dp=2)
    monkeypatch.setattr(sys, "argv", ["bench", "--cp", "2"])
    cp_args = bench.parse_args()
    assert cp_args.parallelism == Parallelism(cp=2)
    assert cp_args.head_chunk_size == 4096
    monkeypatch.setattr(sys, "argv", ["bench", "--cp", "2", "--head-chunk-size", "0"])
    assert bench.parse_args().head_chunk_size == 0


def test_peer_default_requires_a_local_blackwell_fabric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (10, 0))
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda i, j: True)
    argv = [
        "bench",
        "--model",
        "gpt-oss-20b",
        "--weights",
        "pretrained",
        "--ep",
        "2",
        "--lora-rank",
        "32",
        "--expert-compute",
    ]
    for dtype in ("bf16", "mxfp8", "mxfp4", "nvfp4"):
        monkeypatch.setattr(sys, "argv", [*argv, dtype])
        args = bench.parse_args()
        assert (args.ep_backend, args.experts) == ("peer", "cute")
    monkeypatch.setattr(sys, "argv", [*argv, "bf16", "--ep-backend", "torch"])
    assert bench.parse_args().ep_backend == "torch"
    monkeypatch.setattr(sys, "argv", [*argv, "bf16"])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert bench.parse_args().ep_backend == "torch"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda i, j: i > j)
    assert bench.parse_args().ep_backend == "torch"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--dp", "1"], "torchrun WORLD_SIZE is 2"),
        (["--ep", "2"], "does not support expert parallelism"),
        (["--cp", "3"], "torchrun WORLD_SIZE is 2"),
        (["--fsdp", "2"], "requires fsdp=1"),
    ],
)
def test_layout_rejected_before_process_group(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", ["bench", "--device", "cpu", *args])
    monkeypatch.setattr(bench.dist, "init_process_group", lambda *a: pytest.fail())
    with pytest.raises(SystemExit):
        bench.main()
    assert message in capsys.readouterr().err
