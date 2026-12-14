from __future__ import annotations

import json
import sys
import warnings

import pytest
import torch
import torch.distributed as dist

from loom import bench
from loom.parallelism import Parallelism, default_ep_backend, owned_expert_range
from loom.train import ActivationCheckpointing


def test_data_dense_and_expert_layouts_use_the_same_ranks() -> None:
    mesh = Parallelism(num_gpus=16, cp=4, ep=2, fsdp=8)
    assert mesh.dp == 4
    assert mesh.dense_replicas == mesh.expert_replicas == 2
    assert mesh.efsdp == 4
    config = {"num_gpus": 16, "cp": 4, "ep": 2, "fsdp": 8}
    assert json.loads(json.dumps(mesh.to_dict())) == config
    assert Parallelism.from_dict(config) == Parallelism.from_dict(mesh.report()) == mesh

    wider_ep = Parallelism(num_gpus=16, cp=4, ep=8, fsdp=2)
    assert wider_ep.dp == mesh.dp
    assert wider_ep.efsdp == 1
    assert wider_ep.dense_replicas == 8
    assert wider_ep.expert_replicas == 2

    with pytest.raises(ValueError, match="ep=4 must divide fsdp=6"):
        Parallelism(num_gpus=12, cp=3, ep=4, fsdp=6)
    with pytest.raises(ValueError, match="ep=3 must divide num_gpus=16"):
        Parallelism(num_gpus=16, ep=3)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_gpus", True),
        ("num_gpus", "2"),
        ("fsdp", 0),
        ("ep", -1),
        ("cp", 2.0),
    ],
)
def test_degrees_are_strict_positive_integers(
    field: str, value: int | str | float
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Parallelism.from_dict({field: value})


@pytest.mark.parametrize(
    "config", [{"pp": 2}, {"tp": True}, {"fspd": 1}, {"dp": 2}, {"efsdp": 2}]
)
def test_unrecognized_layout(config: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        Parallelism.from_dict(config)


def test_default_dp_follows_torchrun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    base = ["bench", "--model", "gpt-oss-20b"]
    monkeypatch.setattr(sys, "argv", base)
    dp_args = bench.parse_args()
    assert dp_args.parallelism == Parallelism(num_gpus=2)
    assert dp_args.fsdp_reduce_scatter is None
    sharded = [*base, "--fsdp", "2"]
    monkeypatch.setattr(sys, "argv", sharded)
    fsdp_args = bench.parse_args()
    assert fsdp_args.parallelism == Parallelism(num_gpus=2, fsdp=2)
    assert fsdp_args.fsdp_reduce_scatter == "fp32"
    for strategy in ("fp32", "mxfp8_a2a"):
        monkeypatch.setattr(sys, "argv", [*sharded, "--fsdp-reduce-scatter", strategy])
        assert bench.parse_args().fsdp_reduce_scatter == strategy
    monkeypatch.setattr(sys, "argv", [*sharded, "--cp", "2"])
    cp_args = bench.parse_args()
    assert cp_args.parallelism == Parallelism(num_gpus=2, cp=2, fsdp=2)
    assert cp_args.parallelism.dp == 1
    assert cp_args.head_chunk_size == 4096
    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--cp", "2", "--head-chunk-size", "0"],
    )
    assert bench.parse_args().head_chunk_size == 0


@pytest.mark.parametrize(("major", "backend"), [(9, "auto"), (10, "cute")])
def test_peer_default_requires_a_local_supported_fabric(
    major: int,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (major, 0))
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
        assert (args.ep_backend, args.experts) == ("peer", backend)
        assert args.activation_checkpointing is ActivationCheckpointing.PREACT_MXFP8
        if major == 9:
            assert args.expert_weights == "mxfp4"
    monkeypatch.setattr(
        sys, "argv", [*argv, "bf16", "--cp", "2", "--expert-weights", "bf16"]
    )
    args = bench.parse_args()
    assert args.parallelism == Parallelism(num_gpus=2, ep=2, cp=2)
    assert (args.ep_backend, args.experts, args.expert_weights) == (
        "peer",
        backend,
        "bf16",
    )
    monkeypatch.setattr(sys, "argv", [*argv, "bf16", "--ep-backend", "torch"])
    args = bench.parse_args()
    assert args.ep_backend == "torch"
    assert args.activation_checkpointing is ActivationCheckpointing.PREACT_MXFP8
    monkeypatch.setattr(sys, "argv", [*argv, "bf16"])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert bench.parse_args().ep_backend == "torch"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda i, j: i > j)
    assert bench.parse_args().ep_backend == "torch"
    with pytest.raises(ValueError, match="mutual P2P access"):
        args.parallelism.configure_experts(torch.nn.Module(), backend="peer")
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda i, j: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 0))
    assert bench.parse_args().ep_backend == "torch"


def test_peer_ep_needs_one_fabric_to_cross_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = pytest.importorskip("cuda.bindings.driver")

    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (10, 0))
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda i, j: True)
    monkeypatch.setenv("LOOM_FABRIC_PEERS", "0,1")
    assert default_ep_backend(4) == "peer"
    assert default_ep_backend(16) == "torch"
    monkeypatch.setenv("LOOM_FABRIC_PEERS", "0,1,2,3")
    monkeypatch.setattr(driver, "cuDeviceGetAttribute", lambda attr, i: (0, int(i < 3)))
    assert default_ep_backend(16) == "torch"
    monkeypatch.setattr(driver, "cuDeviceGetAttribute", lambda attr, i: (0, 1))
    assert default_ep_backend(16) == "peer"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--dp", "1"], "unrecognized arguments: --dp"),
        (["--fsdp-all-gather", "mxfp8"], "requires --fsdp > 1"),
        (["--fsdp-reduce-scatter", "fp32"], "requires --fsdp > 1"),
        (["--fsdp", "2", "--fsdp-reduce-scatter", "bf16"], "invalid choice"),
        (["--fsdp", "2", "--fsdp-reduce-scatter", "mxfp8"], "invalid choice"),
        (["--ep", "3"], "ep=3 must divide num_gpus=2"),
        (["--cp", "3"], "cp=3 must divide num_gpus=2"),
        (["--fsdp", "3"], "fsdp=3 must divide num_gpus=2"),
    ],
)
def test_layout_rejected_before_process_group(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(sys, "argv", ["bench", "--model", "gpt-oss-20b", *args])
    monkeypatch.setattr(bench.dist, "init_process_group", lambda *a: pytest.fail())
    with pytest.raises(SystemExit):
        bench.main()
    assert message in capsys.readouterr().err


def test_full_expert_bank_fallback_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = Parallelism(num_gpus=2, ep=2)
    assert not dist.is_initialized()
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.warns(UserWarning, match="training_device"):
        assert owned_expert_range(4, layout) is None
    monkeypatch.delenv("WORLD_SIZE")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert owned_expert_range(4, layout) is None
