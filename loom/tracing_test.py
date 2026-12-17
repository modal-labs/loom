import gzip
import json
from pathlib import Path

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import Microbatch, PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig
from loom.tracing import capture_trace
from loom.train import training_optimizer


def test_trace_contains_one_update_and_annotated_cpu_stacks(tmp_path: Path) -> None:
    model = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)]
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    batch = Microbatch(torch.tensor([[1, 3, 5]]))
    path = tmp_path / "traces" / "rank0.json.gz"
    capture_trace(
        model,
        optimizer,
        [batch, batch],
        path=path,
        activities="cpu",
        with_stack=True,
        labels="all",
    )
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    names = [e.get("name") for e in events if e.get("ph") == "X"]
    assert names.count("loom.forward") == names.count("loom.backward") == 2
    assert names.count("loom.optimizer") == 1
    for i in range(2):
        assert names.count(f"loom.layer.{i}.forward") == 2
        assert names.count(f"loom.layer.{i}.backward") == 2
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
        for factor in ("A", "B"):
            assert names.count(f"loom.lora.{projection}.{factor}") == 4
    assert optimizer.state and all(
        s["step"].item() == 1 for s in optimizer.state.values()
    )
    assert any(
        e.get("cat") == "cpu_op"
        and "engine.py" in e.get("args", {}).get("Call stack", "")
        for e in events
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=90))]
)
def test_default_trace_labels_layers_head_chunks_and_optimizer(
    tmp_path: Path,
    device: str,
) -> None:
    if device == "cuda":
        # Kineto can stay CPU-only after the first CPU trace in a process.
        torch.multiprocessing.spawn(
            _cuda_trace, args=(torch.cuda.current_device(), tmp_path), nprocs=1
        )
    else:
        _check_trace_labels(tmp_path, device)


def _cuda_trace(rank: int, index: int, tmp_path: Path) -> None:
    with torch.cuda.device(index):
        _check_trace_labels(tmp_path, "cuda")


def _check_trace_labels(tmp_path: Path, device: str) -> None:
    model = build_test_gpt_oss(device=device, lora_rank=2)
    _, optimizer = training_optimizer(model, torch.device(device), 1e-3)
    batch = Microbatch(torch.arange(1, 7, device=device).view(1, -1))
    path = tmp_path / "trace.json.gz"
    capture_trace(
        model,
        optimizer,
        [batch],
        path=path,
        head_chunk_size=2,
        activities="cpu,cuda" if device == "cuda" else "cpu",
    )
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    expected = [
        "loom.layer.0.forward",
        "loom.layer.1.forward",
        *(["loom.head.forward", "loom.head.backward"] * 3),
        "loom.layer.1.backward",
        "loom.layer.0.backward",
        f"Optimizer.step#{type(optimizer).__name__}.step",
    ]
    for cat in (
        ["user_annotation", "gpu_user_annotation"]
        if device == "cuda"
        else ["user_annotation"]
    ):
        spans = sorted(
            (e for e in events if e.get("cat") == cat), key=lambda e: e["ts"]
        )
        assert [e["name"] for e in spans] == expected
        assert all(a["ts"] + a["dur"] <= b["ts"] for a, b in zip(spans, spans[1:]))


@pytest.mark.parametrize(
    "activities",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu(sm_min=90)),
        pytest.param("cpu,cuda", marks=pytest.mark.gpu(sm_min=90)),
    ],
)
@reference_attention()
def test_phase_trace_brackets_microbatches_and_updates_once(
    tmp_path: Path, activities: str
) -> None:
    device = "cuda" if "cuda" in activities else "cpu"
    model = build_test_gpt_oss(
        device=device,
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)],
    )
    opt = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    ids = torch.tensor([[3, 5, 7, 0]], device=device)
    batches = [
        Microbatch(ids, ids.ne(0)),
        Microbatch(ids, packed=PackedDocuments.from_lengths((2, 2), device)),
    ]
    path = tmp_path / "step.json.gz"
    capture_trace(
        model,
        opt,
        batches,
        mode="phases",
        activities=activities,
        sequence_lengths=[(3,), (2, 2)],
        path=path,
    )
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    phases = [
        e for e in events if e.get("ph") == "X" and e["name"] != "loom.train_step"
    ]
    tracks = {1 if name == "cpu" else 2 for name in activities.split(",")}
    assert {e["tid"] for e in phases} == tracks
    for tid in tracks:
        ordered = sorted((e for e in phases if e["tid"] == tid), key=lambda e: e["ts"])
        assert [e["name"] for e in ordered] == ["loom.forward", "loom.backward"] * 2 + [
            "loom.optimizer"
        ]
        assert [e["args"]["microbatch"] for e in ordered[:-1]] == [1, 1, 2, 2]
        assert [e["args"]["padding_tokens"] for e in ordered[:-1]] == [1, 1, 0, 0]
        assert [e["args"]["sequences"] for e in ordered[:-1]] == [1, 1, 2, 2]
        assert all(e["dur"] > 0 for e in ordered)
    if "cpu" in activities:
        (summary,) = [e["args"] for e in events if e.get("name") == "loom.train_step"]
        assert summary["global_target_tokens"] == 4
        assert summary["real_input_tokens_this_rank"] == 7
        assert summary["processed_tokens_this_rank"] == 8
    assert opt.state and all(s["step"].item() == 1 for s in opt.state.values())
