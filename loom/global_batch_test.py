from __future__ import annotations

import faulthandler
import json
import os
import runpy
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from torch.distributed import TCPStore

from loom._testing import build_test_gpt_oss, run_cpu_workers, use_small_gpt_oss
from loom.flops import estimate_model_flops
from loom.parallelism import Parallelism


@use_small_gpt_oss()
def _bench_worker(rank: int, port: int, args: list[str]) -> None:
    # Use the parent's store for env://, as torchrun does.
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        TORCHELASTIC_USE_AGENT_STORE="True",
    )
    sys.argv = ["loom.bench", *args]
    faulthandler.dump_traceback_later(90, exit=True)
    try:
        runpy.run_module("loom.bench", run_name="__main__", alter_sys=True)
    finally:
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
    store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    run_cpu_workers(
        _bench_worker,
        store.port,
        [
            "--device",
            "cpu",
            "--fsdp",
            str(fsdp),
            *(
                ["--fsdp-all-gather", "mxfp8", "--fsdp-reduce-scatter", "mxfp8_a2a"]
                if fsdp > 1
                else []
            ),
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
    assert report["fsdp_reduce_scatter"] == ("mxfp8_a2a" if fsdp > 1 else None)
    weights = report["numerics"]
    base = weights["model.layers.0.self_attn.q_proj.weight"]
    adapter = weights["model.layers.0.self_attn.q_proj.lora_A.weight"]
    transport = "mxfp8" if fsdp > 1 else None
    assert base["forward_all_gather"] == adapter["forward_all_gather"] == transport
    assert base["gradient_reduce_scatter"] is None
    assert adapter["gradient_reduce_scatter"] == transport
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
    work = estimate_model_flops(model, lengths)
    assert report["mfu"]["global_flops_per_step"] == {
        **asdict(work),
        "total": work.total,
    }
    assert report["mean"]["input_tokens_per_sec_per_rank"] == pytest.approx(
        57 * 1000 / (2 * report["mean"]["total_ms"])
    )
