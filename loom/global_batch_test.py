from __future__ import annotations

import faulthandler
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from loom import bench
from loom._testing import build_test_gpt_oss, run_cpu_workers, use_small_gpt_oss
from loom.parallelism import Parallelism
from loom.train import batch_flop_count


@use_small_gpt_oss()
def _bench_worker(rank: int, store: Path, args: list[str]) -> None:
    os.environ["WORLD_SIZE"] = "2"
    sys.argv = ["loom.bench", "--dtype", "fp32", *args]
    faulthandler.dump_traceback_later(90, exit=True)
    dist.init_process_group("gloo", init_method=store.as_uri(), rank=rank, world_size=2)
    try:
        bench.benchmark(bench.parse_args(), torch.device("cpu"), rank, 2)
    finally:
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("fsdp", [1, 2])
def test_distributed_cli_reports_real_targets_padding_and_flops(
    tmp_path: Path, fsdp: int
) -> None:
    # The last row exceeds the cap. The two ranks train on 30 and 27 tokens.
    path = tmp_path / "rows.npz"
    offsets = np.cumsum([0, 7, 7, 7, 7, 2, 7, 7, 6, 4, 3, 6], dtype=np.int64)
    np.savez(path, tokens=np.arange(offsets[-1], dtype=np.int32), offsets=offsets)
    output = tmp_path / "report.json"
    run_cpu_workers(
        _bench_worker,
        tmp_path / "store",
        [
            "--fsdp",
            str(fsdp),
            *(["--fsdp-reduce-scatter", "bf16_a2a"] if fsdp > 1 else []),
            "--model",
            "gpt-oss-20b",
            "--lora-rank",
            "2",
            "--token-file",
            str(path),
            "--global-batch-tokens",
            "60",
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
    )
    report = json.loads(output.read_text())
    assert "fsdp_all_gather" not in report
    assert report["fsdp_reduce_scatter"] == ("bf16_a2a" if fsdp > 1 else None)
    weights = report["numerics"]
    base = weights["model.layers.0.self_attn.q_proj.weight"]
    adapter = weights["model.layers.0.self_attn.q_proj.lora_A.weight"]
    for weight in (base, adapter):
        assert weight["forward_all_gather"] == (weight["storage"] if fsdp > 1 else None)
    assert base["gradient_reduce_scatter"] is None
    assert adapter["gradient_reduce_scatter"] == ("bf16" if fsdp > 1 else None)
    assert adapter["master"] == adapter["gradient"] == "fp32"
    assert report["global_batch_tokens"] == 60
    assert report["real_input_tokens_per_step"] == 57
    layout = report["parallelism"]
    assert layout["dp"] == layout["num_gpus"] == 2
    assert layout["efsdp"] == fsdp
    assert layout["dense_replicas"] == layout["expert_replicas"] == 2 // fsdp
    assert layout["pp"] == layout["tp"] == 1
    assert Parallelism.from_dict(layout) == Parallelism(num_gpus=2, fsdp=fsdp)
    assert [(r["dp_rank"], r["fsdp_rank"]) for r in report["ranks"]] == [
        (i, i % fsdp) for i in range(2)
    ]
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

    model = build_test_gpt_oss(lora_rank=2)
    work = batch_flop_count(model, lengths)
    assert report["mfu"]["global_flops_per_step"] == {
        **asdict(work),
        "total": work.total,
    }
    assert report["mean"]["input_tokens_per_sec_per_gpu"] == pytest.approx(
        57 * 1000 / (2 * report["mean"]["total_ms"])
    )


def test_throughput_and_mfu_use_the_slowest_rank_per_step() -> None:
    def step(fwd: int, bwd: int) -> dict[str, int]:
        stats = dict(optimizer_ms=1, loss=1, target_tokens=80, grad_norm=1)
        return dict(forward_ms=fwd, backward_ms=bwd, total_ms=fwd + bwd + 1, **stats)

    # The slowest rank changes between steps, and between forward and backward.
    ranks = [
        {
            "steps": [step(5, 1), step(1, 1)],
            "useful_flops_per_step": {"forward": 3e9},
            "compute_peak": {"tflops_per_gpu": 1},
        },
        {
            "steps": [step(1, 3), step(3, 5)],
            "useful_flops_per_step": {"forward": 9e9},
            "compute_peak": {"tflops_per_gpu": 2},
        },
    ]
    _, mean = bench.summarize(ranks, input_tokens=160, world_size=2)
    assert mean["input_tokens_per_sec_per_gpu"] == pytest.approx(80 / 0.008)
    mfu = bench.summarize_mfu(ranks, mean)
    # 12 GFLOPs at 3 TFLOP/s over an average 8 ms step, including 1 ms for the optimizer.
    assert mfu["step_percent"] == pytest.approx(50)
    assert mfu["forward_backward_percent"] == pytest.approx(100 * 4 / 7)
