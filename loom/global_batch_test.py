import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from loom.bench import plan_token_batches
from loom.flops import estimate_model_flops
from loom.models import build_model
from loom.parallelism import Parallelism


@pytest.mark.parametrize("world_size", [1, 4])
def test_power_of_two_token_batch(world_size: int) -> None:
    layouts = [
        plan_token_batches(2**20, 512, 16, world_size, rank)
        for rank in range(world_size)
    ]
    for layout in layouts:
        assert len(layout) == 128 // world_size
        assert all(tuple(lengths) == (512,) * 16 for lengths in layout)
    assert (
        sum(sum(n - 1 for n in batch) for layout in layouts for batch in layout)
        == 1_046_528
    )


def test_even_length_documents_with_uneven_rank_budgets() -> None:
    layouts = [plan_token_batches(10, 2, 2, 2, rank) for rank in range(2)]
    assert len(layouts[0]) == len(layouts[1])
    assert sorted(sum(map(sum, layout)) for layout in layouts) == [4, 6]
    assert all(1 <= len(batch) <= 2 for layout in layouts for batch in layout)
    assert all(n == 2 for layout in layouts for batch in layout for n in batch)


@pytest.mark.parametrize(
    ("tokens", "length", "world_size"),
    [
        (9, 2, 1),  # All documents contain exactly two tokens.
        (3, 8, 2),  # Each DDP rank needs a document with a next-token target.
    ],
)
def test_unrepresentable_budget_is_rejected(
    tokens: int, length: int, world_size: int
) -> None:
    with pytest.raises(ValueError):
        plan_token_batches(tokens, length, 2, world_size, 0)


def test_distributed_cli_reports_real_targets_padding_and_flops(tmp_path: Path) -> None:
    # Rank quotas straddle a whole microbatch boundary (28 and 29 tokens).
    # Both ranks still need the same number of backward calls.
    output = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--module",
            "loom.bench",
            "--device",
            "cpu",
            "--model",
            "tiny-moe",
            "--lora-rank",
            "2",
            "--global-batch-tokens",
            "57",
            "--seq-len",
            "7",
            "--microbatch-size",
            "2",
            "--pad-to-longest",
            "--routing",
            "--steps",
            "1",
            "--warmup",
            "0",
            "--output",
            str(output),
        ],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    report = json.loads(output.read_text())
    assert report["global_batch_tokens"] == report["real_input_tokens_per_step"] == 57
    layout = report["parallelism"]
    assert layout["dp"] == layout["dp_replicas"] == len(report["ranks"]) == 2
    assert layout["pp"] == layout["tp"] == 1
    assert Parallelism.from_dict(layout) == Parallelism(dp=2)
    lengths = []
    for rank in report["ranks"]:
        calls = rank["microbatch_layout"]
        assert sum(group["count"] for group in calls) == report["microbatches_per_rank"]
        docs = []
        for group in calls:
            assert 1 <= sum(group["sequences_by_length"].values()) <= 2
            for length, rows in group["sequences_by_length"].items():
                docs.extend([int(length)] * (rows * group["count"]))
        assert sum(docs) == rank["real_input_tokens_per_step"]
        assert all(2 <= n <= 7 for n in docs)
        lengths.extend(docs)
    assert sum(lengths) == 57
    assert report["sequences_per_step"] == len(lengths)
    assert report["steps"][0]["target_tokens"] == 57 - len(lengths)

    # Independently count all physical rows via the model's two top-k assignments.
    rows = 57 + report["padding_tokens_per_step"]
    assert rows > 57
    for layer in range(2):
        assert (
            sum(sum(r["expert_rows_by_layer"][layer]) for r in report["ranks"])
            == 2 * rows
        )

    model = build_model("tiny-moe", lora_rank=2)
    work = estimate_model_flops(model, lengths)
    assert report["mfu"]["global_flops_per_step"] == {
        **asdict(work),
        "total": work.total,
    }
    assert report["mean"]["input_tokens_per_sec_per_rank"] == pytest.approx(
        57 * 1000 / (2 * report["mean"]["total_ms"])
    )
