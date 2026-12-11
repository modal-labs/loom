import json
import sys

import pytest

from loom import bench
from loom.parallelism import Parallelism


def test_expert_mesh_overlays_dense_ranks():
    mesh = Parallelism(dp=2, fsdp=4, ep=8, cp=2)
    assert mesh.world_size == 16
    assert Parallelism.from_dict(json.loads(json.dumps(mesh.to_dict()))) == mesh
    with pytest.raises(ValueError, match="must divide dense world size"):
        Parallelism(dp=2, fsdp=4, ep=3)


def test_legacy_report_config():
    legacy = {"dp_replicas": 2, "fsdp": 1, "ep": 1, "cp": 1, "pp": 1, "tp": 1}
    config = Parallelism.from_dict(legacy)
    assert config == Parallelism(dp=2)
    assert config.to_dict() == {"dp": 2, "fsdp": 1, "ep": 1, "cp": 1}
    assert Parallelism.from_dict({"dp": 2, **legacy}) == config
    with pytest.raises(ValueError, match="disagree"):
        Parallelism.from_dict({"dp": 3, **legacy})


@pytest.mark.parametrize("field", ["dp", "fsdp", "ep", "cp", "dp_replicas"])
@pytest.mark.parametrize("value", [True, 0, -1, 2.0, "2"])
def test_degrees_are_strict_positive_integers(field, value):
    with pytest.raises(ValueError, match="positive integer"):
        Parallelism.from_dict({field: value})


@pytest.mark.parametrize("config", [{"pp": 2}, {"tp": True}, {"fspd": 1}])
def test_unrecognized_layout(config):
    with pytest.raises(ValueError):
        Parallelism.from_dict(config)


def test_default_dp_follows_torchrun(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", ["bench"])
    assert bench.parse_args().parallelism == Parallelism(dp=2)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--dp", "1"], "torchrun WORLD_SIZE is 2"),
        (["--ep", "2"], "replicated DDP backend"),
        (["--cp", "2"], "replicated DDP backend"),
        (["--fsdp", "2"], "replicated DDP backend"),
    ],
)
def test_layout_rejected_before_process_group(monkeypatch, capsys, args, message):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", ["bench", "--device", "cpu", *args])
    monkeypatch.setattr(bench.dist, "init_process_group", lambda *a: pytest.fail())
    with pytest.raises(SystemExit):
        bench.main()
    assert message in capsys.readouterr().err


def test_report_is_reusable_config(tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--device",
            "cpu",
            "--microbatches",
            "1",
            "--seq-len",
            "4",
            "--dp",
            "1",
            "--fsdp",
            "1",
            "--cp",
            "1",
            "--ep",
            "1",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report),
        ],
    )
    bench.main()
    layout = json.loads(report.read_text())["parallelism"]
    assert layout["dp"] == layout["dp_replicas"] == layout["pp"] == layout["tp"] == 1
    assert Parallelism.from_dict(layout) == Parallelism()
