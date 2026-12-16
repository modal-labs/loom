import gzip
import json
import sys
from pathlib import Path

import pytest
import torch

from loom._testing import small_gpt_oss_config, use_small_gpt_oss
from loom.bench import _unpacked_capacity, summarize
from loom.train import ActivationCheckpointing, ActivationOffload, TrainingConfig


def test_unpacked_capacity_aligns_each_row_for_cp() -> None:
    rows = [(1026, 1026), (1026,)]
    assert _unpacked_capacity(rows, 4) == 2 * 1028
    assert _unpacked_capacity(rows, 1) == 2 * 1026


def test_summary_uses_slowest_rank_each_step_before_averaging() -> None:
    def step(
        forward: float, backward: float, optimizer: float, total: float
    ) -> dict[str, float]:
        return dict(
            forward_ms=forward,
            backward_ms=backward,
            optimizer_ms=optimizer,
            total_ms=total,
            target_tokens=160,
            loss=1.0,
            grad_norm=2.0,
        )

    ranks = [
        {"steps": [step(9, 3, 1, 16), step(3, 4, 4, 16)]},
        {"steps": [step(2, 8, 4, 18), step(2, 9, 2, 15)]},
    ]
    rows, averages = summarize(ranks, input_tokens=200, world_size=2)
    # The slowest forward and slowest backward can be on different ranks.
    assert [s["forward_backward_ms"] for s in rows] == [12, 11]
    assert [s["total_ms"] for s in rows] == [18, 16]
    assert averages["forward_ms"] == 6
    assert averages["backward_ms"] == 8.5
    assert averages["optimizer_ms"] == 4
    assert averages["input_tokens_per_sec_per_gpu"] == pytest.approx(100 / 0.017)
    assert averages["target_tokens_per_sec_per_gpu"] == pytest.approx(80 / 0.017)
    assert averages["forward_backward_input_tokens_per_sec_per_gpu"] == pytest.approx(
        100 / 0.0115
    )


def test_mfu_uses_sum_of_work_and_peaks_with_elapsed_time() -> None:
    from loom.bench import summarize_mfu

    def rank(work: dict[str, int], peak: float | None) -> dict[str, object]:
        return {"useful_flops_per_step": work, "compute_peak": {"tflops_per_gpu": peak}}

    counts = {
        "forward": 2_000_000_000,
        "backward_activation": 1_000_000_000,
        "backward_weight": 0,
    }
    other = {k: 2 * value for k, value in counts.items()}
    ranks = [rank(counts, 1), rank(other, 2)]
    times = {"forward_backward_ms": 4.0, "total_ms": 5.0}
    mfu = summarize_mfu(ranks, times)
    assert mfu["denominator"] == "dense_bf16_tensor_core_peak"
    assert mfu["dense_bf16_peak_tflops_by_rank"] == [1, 2]
    assert mfu["global_flops_per_step"]["total"] == 9_000_000_000
    assert mfu["step_percent"] == pytest.approx(60.0)
    assert mfu["forward_backward_percent"] == pytest.approx(75.0)
    assert mfu["step_tflops_per_rank"] == pytest.approx(0.9)
    assert summarize_mfu([rank(counts, None)], times)["step_percent"] is None


@use_small_gpt_oss()
def test_phase_trace_cli_passes_real_lengths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loom import bench

    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--model",
            "gpt-oss-20b",
            *"--dtype fp32 --microbatches 2 --seq-len 3,5 --pad-to-longest".split(),
            *"--warmup 0 --steps 1 --trace-mode phases --trace-activities cpu".split(),
            "--trace-dir",
            str(tmp_path),
            "--output",
            str(report),
        ],
    )
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
    rank = json.loads(report.read_text())["ranks"][0]
    assert rank["host"]["usable_cpus"] >= 1
    trace = rank["trace"]
    assert trace["mode"] == "phases" and trace["activities"] == ["cpu"]
    with gzip.open(tmp_path / trace["file"], "rt") as stream:
        events = json.load(stream)["traceEvents"]
    forward = [e["args"] for e in events if e.get("name") == "loom.forward"]
    assert [(e["real_input_tokens"], e["processed_tokens"]) for e in forward] == [
        (3, 5),
        (5, 5),
    ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--device", "cpu"], "unrecognized arguments: --device"),
        (["--trace-mode", "phases"], "--trace-dir"),
        (["--trace-dir", ".", "--trace-mode", "phases", "--trace-stacks"], "operators"),
        (["--trace-dir", ".", "--trace-activities", "cuda", "--trace-stacks"], "CPU"),
        (["--global-batch-tokens", "1024"], "--token-file"),
        (["--moe-cuda-graph-max-tokens", "-1"], "must be nonnegative"),
        (["--offload-optimizer-state", "maybe"], "expected true or false"),
        (["--offload-activations", "preact"], "--offload-activations"),
        (["--offload-activations", "none,layer"], "--offload-activations"),
        (["--offload-activations", "layer,layer"], "duplicate targets"),
        (["--activation-checkpointing", "layer_offload"], "--activation-checkpointing"),
    ],
)
def test_cli_rejects_incompatible_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    message: str,
) -> None:
    from loom.bench import parse_args

    monkeypatch.setattr(sys, "argv", ["loom.bench", "--model", "gpt-oss-20b", *options])
    with pytest.raises(SystemExit):
        parse_args()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--microbatch-tokens", "--pack-tokens"])
def test_microbatch_token_limit_without_global_budget(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    from loom.bench import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--model",
            "gpt-oss-20b",
            "--token-file",
            "rows.npz",
            flag,
            "1024",
        ],
    )
    args = parse_args()
    assert args.pack_tokens == 1024
    assert args.moe_cuda_graph_max_tokens == 16_384
    assert args.activation_checkpointing is ActivationCheckpointing.PREACT_MXFP8


def test_activation_offload_json() -> None:
    for targets in ([], ["layer"]):
        options = json.loads(json.dumps({"offload_activations": targets}))
        config = TrainingConfig(**options)
        assert isinstance(config.offload_activations, tuple)
        assert all(isinstance(t, ActivationOffload) for t in config.offload_activations)
        assert json.loads(json.dumps(config.offload_activations)) == targets


def test_activation_checkpointing_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from loom.bench import parse_args

    base = ["loom.bench", "--model", "gpt-oss-20b", "--activation-checkpointing"]
    for policy in ActivationCheckpointing:
        monkeypatch.setattr(sys, "argv", [*base, policy.value])
        args = parse_args()
        assert args.activation_checkpointing is policy
        assert args.offload_activations == (ActivationOffload.LAYER,)
        assert args.offload_optimizer_state is True
    custom = ["loom.bench", "--model", "custom:factory"]
    monkeypatch.setattr(sys, "argv", [*custom, "--no-offload-optimizer-state"])
    args = parse_args()
    assert args.activation_checkpointing is None
    assert args.offload_activations == (ActivationOffload.LAYER,)
    assert args.offload_optimizer_state is False
    monkeypatch.setattr(
        sys,
        "argv",
        [*custom, "--offload-activations", "none", "--offload-optimizer-state", "true"],
    )
    args = parse_args()
    assert args.offload_activations == ()
    assert args.offload_optimizer_state is True
    monkeypatch.setattr(sys, "argv", [*custom, "--activation-checkpointing", "layer"])
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize("model", ["gpt-oss-20b", "gpt-oss-120b"])
def test_pretrained_cli_resolves_resident_expert_format(
    model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loom.bench import parse_args

    base = ["loom.bench", "--model", model, "--weights", "pretrained"]
    for flags, expected in (
        ([], "mxfp4"),
        (["--expert-weights", "bf16"], "bf16"),
        (["--lora-rank", "0"], "bf16"),
        (["--expert-compute", "mxfp8"], "mxfp4"),
    ):
        monkeypatch.setattr(sys, "argv", [*base, *flags])
        args = parse_args()
        assert args.expert_weights == expected
        assert args.activation_checkpointing is ActivationCheckpointing.PREACT_MXFP8
    for flags in (
        ["--expert-weights", "mxfp4", "--lora-rank", "0"],
        ["--expert-weights", "bf16", "--expert-compute", "mxfp4"],
        ["--expert-compute", "mxfp4", "--lora-rank", "0"],
    ):
        monkeypatch.setattr(sys, "argv", [*base, *flags])
        with pytest.raises(SystemExit):
            parse_args()


@use_small_gpt_oss()
def test_head_chunk_size_for_full_and_adapter_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loom import bench

    base = ["loom.bench", "--model", "gpt-oss-20b", "--head-chunk-size"]
    for flags in (
        [],
        ["--lora-rank", "0"],
        ["--lora-adapters", json.dumps([{"rank": 32, "train_unembed": False}])],
    ):
        monkeypatch.setattr(sys, "argv", [*base, "4", *flags])
        assert bench.parse_args().head_chunk_size == 4
    monkeypatch.setattr(sys, "argv", [*base, "-1"])
    with pytest.raises(SystemExit):
        bench.parse_args()


@use_small_gpt_oss()
def test_layer_checkpoint_cli_preserves_two_adamw_updates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from loom import bench

    output = tmp_path / "report.json"
    command = [
        "bench",
        *"--model gpt-oss-20b --dtype fp32 --seq-len 7".split(),
        *"--microbatch-size 2 --microbatches 1".split(),
        "--lora-adapters",
        json.dumps([{"rank": 32, "train_unembed": False}] * 2),
        "--moe-cuda-graph-max-tokens",
        "1537",
        *"--head-chunk-size 3 --warmup 0 --steps 2".split(),
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", command)
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
    baseline = json.loads(output.read_text())
    assert baseline["activation_checkpointing"] == "preact_mxfp8"
    assert baseline["expert_precision"]["projection_backend"] == "torch"
    assert baseline["requested_moe_cuda_graph_max_tokens"] == 1537
    assert baseline["moe_cuda_graph_max_tokens"] == 0
    assert baseline["offload_activations"] == ["layer"]
    assert baseline["offload_optimizer_state"] is True
    assert (
        baseline["lora_adapters"]
        == [
            dict(
                rank=32,
                train_attn=True,
                train_mlp=True,
                train_unembed=False,
                alpha=None,
            )
        ]
        * 2
    )
    cfg = small_gpt_oss_config()
    attention_targets = {
        f"model.layers.{i}.self_attn.{projection}"
        for i in range(cfg.num_hidden_layers)
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
    }
    assert set(baseline["lora_targets"]) == attention_targets | {
        "experts.gate_proj",
        "experts.up_proj",
        "experts.down_proj",
    }
    assert baseline["lora_rank"] == 32
    width = cfg.hidden_size + cfg.num_local_experts * cfg.intermediate_size
    per_layer = 3 * baseline["lora_rank"] * width
    assert (
        baseline["expert_precision"]["expert_adapter_parameters"]
        == cfg.num_hidden_layers * baseline["num_adapters"] * per_layer
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *command,
            *"--activation-checkpointing layer".split(),
            *"--offload-activations none --offload-optimizer-state false".split(),
        ],
    )
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
    checkpointed = json.loads(output.read_text())
    assert checkpointed["activation_checkpointing"] == "layer"
    assert checkpointed["offload_activations"] == []
    assert checkpointed["offload_optimizer_state"] is False
    for actual, expected in zip(checkpointed["steps"], baseline["steps"], strict=True):
        assert actual["target_tokens"] == expected["target_tokens"]
        assert actual["loss"] == pytest.approx(expected["loss"], abs=1e-6)
        assert actual["grad_norm"] == pytest.approx(expected["grad_norm"], rel=1e-6)
