import gzip
import json

import pytest
import torch

from loom.engine import Microbatch
from loom.engine import PackedDocuments
from loom.models import build_model
from loom.tracing import capture_trace


def test_trace_contains_one_update_and_annotated_cpu_stacks(tmp_path):
    model = build_model("tiny-dense", lora_rank=2)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    batch = Microbatch(torch.tensor([[1, 3, 5]]))
    path = tmp_path / "traces" / "rank0.json.gz"
    capture_trace(
        model, optimizer, [batch, batch], path=path, activities="cpu", with_stack=True
    )
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    names = [e.get("name") for e in events if e.get("ph") == "X"]
    assert names.count("loom.forward") == names.count("loom.backward") == 2
    assert names.count("loom.optimizer") == 1
    for projection in ("q_proj", "v_proj"):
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


def test_phase_trace_counts_documents_inside_one_pack(tmp_path):
    class TokenClassifier(torch.nn.Embedding):
        def forward(self, ids, *, packed):
            assert packed.physical_lengths == (4, 4)
            return super().forward(ids)

    model = TokenClassifier(8, 8)
    ids = torch.tensor([[1, 2, 3, 0, 4, 5, 6, 7]])
    pack = Microbatch(ids, ids.ne(0), PackedDocuments.from_lengths([4, 4], "cpu"))
    path = tmp_path / "packed.json.gz"
    capture_trace(
        model,
        torch.optim.SGD(model.parameters(), lr=0.001),
        [pack],
        mode="phases",
        activities="cpu",
        sequence_lengths=[(3, 4)],
        path=path,
    )
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    forward = next(e["args"] for e in events if e.get("name") == "loom.forward")
    assert (
        forward["sequences"],
        forward["real_input_tokens"],
        forward["padding_tokens"],
    ) == (2, 7, 1)
    total = next(e["args"] for e in events if e.get("name") == "loom.train_step")
    assert total["global_target_tokens"] == 5


@pytest.mark.parametrize("activities", ["cpu", "cuda", "cpu,cuda"])
def test_phase_trace_brackets_microbatches_and_updates_once(tmp_path, activities):
    device = "cuda" if "cuda" in activities else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA timing events require a CUDA device")
    model = build_model("tiny-dense", device=device, lora_rank=2)
    opt = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    ids = torch.tensor([[3, 5, 7, 0]], device=device)
    batches = [Microbatch(ids, ids.ne(0)), Microbatch(ids)]
    path = tmp_path / "step.json.gz"
    capture_trace(
        model,
        opt,
        batches,
        mode="phases",
        activities=activities,
        sequence_lengths=[(3,), (4,)],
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
        assert all(e["dur"] > 0 for e in ordered)
    if "cpu" in activities:
        (summary,) = [e["args"] for e in events if e.get("name") == "loom.train_step"]
        assert summary["global_target_tokens"] == 5
        assert summary["real_input_tokens_this_rank"] == 7
        assert summary["processed_tokens_this_rank"] == 8
    assert opt.state and all(s["step"].item() == 1 for s in opt.state.values())
