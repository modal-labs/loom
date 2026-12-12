import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

moe_bench = SimpleNamespace(
    **runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "experiments" / "moe_bench.py")
    )
)


def test_output_waves_include_per_expert_tails_and_ctas_per_mma():
    counts = [0, 1, 257]
    # Three nonempty M tiles and three N tiles. Only the 2-SM mainloop
    # consumes two CTAs per logical output tile.
    two = moe_bench.tile_geometry(counts, 260, (256, 128, 2, 1), 152)
    assert two["output_tiles"] == 9
    assert two["ctas_per_mma"] == 2
    assert two["estimated_waves"] == pytest.approx(18 / 152)
    one = moe_bench.tile_geometry(counts, 260, (128, 128, 1, 1), 152)
    assert one["output_tiles"] == 12
    assert one["ctas_per_mma"] == 1
    assert one["estimated_waves"] == pytest.approx(12 / 152)


def test_inkling_benchmark_counts_and_dense_bf16_mfu():
    assert moe_bench.make_counts(17, 4, skew=True) == [0, 5, 8, 4]
    counts = moe_bench.make_counts(524288, 24, skew=False)
    assert sum(counts) == 524288
    assert max(counts) - min(counts) == 1
    results = moe_bench.as_stats([0.9, 1.0, 1.1], flops=10**12, peak=2500)
    assert results["bf16_equivalent_mfu_percent"] == pytest.approx(40.0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--storage", "nvfp4", "--train-base"], "requires a BF16 base"),
        (["--storage", "mxfp8", "--train-base"], "requires a BF16 base"),
        (
            ["--storage", "nvfp4", "--native-blockscaled", "--train-base"],
            "requires a BF16 base",
        ),
        (["--schedules", "adapter-stream"], "positive LoRA rank"),
        (["--stage", "projections", "--lora-rank", "64"], "projection sweep"),
    ],
)
def test_incompatible_bench_options_fail_before_cuda(
    monkeypatch, capsys, tmp_path, options, message
):
    argv = ["moe_bench", "--output", str(tmp_path / "result.json"), *options]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        moe_bench.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
