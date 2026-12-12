from copy import deepcopy
import json
import sys

import pytest
import torch

from loom.bench import make_batches, summarize
from loom.engine import train_step
from loom.models import build_model


def test_padding_replays_same_tokens_targets_and_update():
    torch.manual_seed(7)
    model = build_model("tiny-dense")
    padded_model = deepcopy(model)
    lengths = [5, 2, 3]
    batch_args = (lengths, 2, model.vocab_size, 12, torch.device("cpu"))
    native = make_batches(*batch_args, pad_to_longest=False)
    padded = make_batches(*batch_args, pad_to_longest=True, pad_token_id=19)

    assert sum(b.input_ids.numel() for b in native) == 20
    assert sum(b.input_ids.numel() for b in padded) == 30
    for length, original, batch in zip(lengths, native, padded, strict=True):
        torch.testing.assert_close(original.input_ids, batch.input_ids[:, :length])
        assert torch.all(batch.input_ids[:, length:] == 19)
        assert batch.loss_mask[:, :length].all()
        assert not batch.loss_mask[:, length:].any()

    native_result = train_step(
        model, torch.optim.SGD(model.parameters(), lr=0.1), native
    )
    padded_result = train_step(
        padded_model,
        torch.optim.SGD(padded_model.parameters(), lr=0.1),
        padded,
    )
    # Each of the six independent sequences loses one target at the left edge.
    assert native_result.target_tokens == padded_result.target_tokens == 14
    assert padded_result.loss == pytest.approx(native_result.loss, rel=1e-6)
    for a, b in zip(model.parameters(), padded_model.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_summary_uses_slowest_rank_each_step_before_averaging():
    def step(forward, backward, optimizer, total):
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


def test_mfu_uses_sum_of_work_and_peaks_with_elapsed_time():
    from loom.bench import summarize_mfu

    def rank(work, peak):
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
    assert summarize_mfu([rank(None, 1)], times)["global_flops_per_step"] is None


def test_phase_trace_cli_passes_real_lengths(tmp_path, monkeypatch):
    from loom import bench, tracing

    received = {}

    def capture(model, optimizer, batches, **options):
        received.update(options)
        assert [tuple(b.input_ids.shape) for b in batches] == [(1, 5), (1, 5)]

    monkeypatch.setattr(tracing, "capture_trace", capture)
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--device",
            "cpu",
            "--microbatches",
            "2",
            "--seq-len",
            "3,5",
            "--pad-to-longest",
            "--trace-dir",
            str(tmp_path),
            "--trace-mode",
            "phases",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report),
        ],
    )
    bench.main()
    assert received["mode"] == "phases"
    assert received["sequence_lengths"] == [(3,), (5,)]
    trace = json.loads(report.read_text())["ranks"][0]["trace"]
    assert trace["mode"] == "phases" and trace["activities"] == ["cpu"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--trace-mode", "phases"], "--trace-dir"),
        (["--trace-dir", ".", "--trace-mode", "phases", "--trace-stacks"], "operators"),
        (["--trace-dir", ".", "--trace-activities", "cuda", "--trace-stacks"], "CPU"),
    ],
)
def test_trace_cli_rejects_incompatible_options(monkeypatch, capsys, options, message):
    from loom.bench import parse_args

    monkeypatch.setattr(sys, "argv", ["loom.bench", *options])
    with pytest.raises(SystemExit):
        parse_args()
    assert message in capsys.readouterr().err


def test_grouped_experts_require_gpt_oss_cuda_bf16(monkeypatch, capsys):
    from loom import bench

    monkeypatch.setattr(
        sys, "argv", ["loom.bench", "--model", "tiny-moe", "--experts", "grouped"]
    )
    with pytest.raises(SystemExit):
        bench.parse_args()
    assert "GPT-OSS preset" in capsys.readouterr().err
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--model",
            "gpt-oss-tiny",
            "--experts",
            "grouped",
            "--lora-rank",
            "0",
        ],
    )
    with pytest.raises(SystemExit):
        bench.parse_args()
    assert "frozen expert weights" in capsys.readouterr().err
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--device",
            "cpu",
            "--model",
            "gpt-oss-20b",
            "--experts",
            "grouped",
        ],
    )
    with pytest.raises(ValueError, match="CUDA and BF16"):
        bench.main()


def test_gpt_oss_cli_preserves_eager_expert_default(monkeypatch, tmp_path):
    from loom import bench

    pytest.importorskip("transformers")
    base = [
        "loom.bench",
        "--device",
        "cpu",
        "--model",
        "gpt-oss-tiny",
        "--microbatches",
        "1",
        "--seq-len",
        "4",
        "--warmup",
        "0",
        "--steps",
        "1",
        "--output",
        str(tmp_path / "report.json"),
    ]
    outputs = []
    for options in ([], ["--experts", "eager"]):
        monkeypatch.setattr(sys, "argv", [*base, *options])
        bench.main()
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["experts"] == "eager"
        assert report["lora_scope"] == "all"
        assert set(report["lora_targets"]) == {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        }
        assert (
            report["expert_precision"]["expert_adapter_parameters"]
            == 3 * 8 * (64 + 4 * 64) * 2
        )
        row = report["steps"][0]
        outputs.append((row["loss"], row["grad_norm"], row["target_tokens"]))
    assert outputs[0] == outputs[1]


def test_pretrained_cli_resolves_resident_expert_format(monkeypatch):
    from loom.bench import parse_args

    base = ["loom.bench", "--model", "gpt-oss-20b", "--weights", "pretrained"]
    for flags, expected in (
        ([], ("mxfp4", "fused")),
        (["--lora-scope", "qv"], ("mxfp4", "fused")),
        (["--expert-weights", "bf16"], ("bf16", "eager")),
        (["--lora-rank", "0"], ("bf16", "eager")),
        (["--experts", "eager"], ("mxfp4", "eager")),
        (["--experts", "cute"], ("bf16", "cute")),
        (["--experts", "fused-tiles"], ("mxfp4", "fused-tiles")),
    ):
        monkeypatch.setattr(sys, "argv", [*base, *flags])
        args = parse_args()
        assert (args.expert_weights, args.experts) == expected
        assert args.lora_scope == (
            None if args.lora_rank == 0 else "qv" if "--lora-scope" in flags else "all"
        )
    for flags in (
        ["--lora-scope", "all", "--lora-rank", "0"],
        ["--expert-weights", "mxfp4", "--experts", "grouped"],
        ["--expert-weights", "mxfp4", "--experts", "cute"],
        ["--expert-weights", "mxfp4", "--lora-rank", "0"],
        ["--expert-weights", "bf16", "--experts", "fused"],
    ):
        monkeypatch.setattr(sys, "argv", [*base, *flags])
        with pytest.raises(SystemExit):
            parse_args()


def test_head_backend_defaults_and_constraints(monkeypatch):
    from loom import bench

    monkeypatch.setattr(sys, "argv", ["loom.bench", "--head-chunk-size", "4"])
    assert bench.parse_args().head_backend == "eager"
    base = ["loom.bench", "--head-backend", "fused"]
    for flags in (
        ["--head-chunk-size", "4"],
        ["--model", "gpt-oss-tiny"],
        ["--model", "gpt-oss-tiny", "--head-chunk-size", "4", "--lora-rank", "0"],
    ):
        monkeypatch.setattr(sys, "argv", [*base, *flags])
        with pytest.raises(SystemExit):
            bench.parse_args()
    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--model", "gpt-oss-tiny", "--head-chunk-size", "4", "--device", "cpu"],
    )
    with pytest.raises(ValueError, match="--head-backend fused requires CUDA and BF16"):
        bench.main()
