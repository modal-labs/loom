import hashlib
import json
import sys

import pytest
import torch

from loom import bench
from loom.token_file import (
    file_microbatches,
    pack_file_rows,
    load_token_file,
    plan_file_batches,
    plan_ragged_batches,
)

np = pytest.importorskip("numpy")


def test_repartitioning_file_preserves_row_ids(tmp_path):
    path = tmp_path / "tokens.npy"
    rows = np.arange(32, dtype=np.int32).reshape(8, 4)
    np.save(path, rows)
    array, _ = load_token_file(path, 4)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        for world_size in (1, 2):
            seen = []
            for rank in range(world_size):
                layout, (start, stop) = plan_file_batches(
                    array.shape, 24, None, 2, world_size, rank
                )
                batches = file_microbatches(
                    array, layout, start, 32, torch.device(device)
                )
                ids = torch.cat([b.input_ids for b in batches])
                assert ids.device.type == device
                assert ids.dtype == torch.long
                assert all(b.loss_mask.all() for b in batches)
                assert ids.tolist() == rows[start:stop].tolist()
                seen.extend(ids.tolist())
            assert seen == rows[:6].tolist()


def test_token_file_cli_trains_on_corpus_rows(tmp_path, monkeypatch):
    path = tmp_path / "tokens.npy"
    rows = np.arange(16, dtype=np.int32).reshape(4, 4)
    np.save(path, rows)
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--device",
            "cpu",
            "--seq-len",
            "4",
            "--token-file",
            str(path),
            "--global-batch-tokens",
            "12",
            "--microbatch-size",
            "2",
            "--steps",
            "1",
            "--warmup",
            "0",
            "--output",
            str(report_path),
        ],
    )
    seen = []
    build_model = bench.build_model

    def capture_model_inputs(*args, **kwargs):
        model = build_model(*args, **kwargs)
        model.register_forward_pre_hook(
            lambda _, inputs: seen.extend(inputs[0].tolist())
        )
        return model

    monkeypatch.setattr(bench, "build_model", capture_model_inputs)
    bench.main()
    report = json.loads(report_path.read_text())
    assert seen == rows[:3].tolist()
    assert report["data"]["kind"] == "token_file"
    assert report["data"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["ranks"][0]["source_row_range"] == [0, 3]
    assert report["real_input_tokens_per_step"] == 12
    assert report["steps"][0]["target_tokens"] == 9


def test_token_file_validates_shape_row_count_and_token_range(tmp_path):
    path = tmp_path / "tokens.npy"
    rows = np.zeros((3, 4), dtype=np.int32)
    np.save(path, rows)
    with pytest.raises(ValueError):
        load_token_file(path, 5)
    with pytest.raises(ValueError):
        plan_file_batches(rows.shape, 16, None, 2, 1, 0)
    with pytest.raises(ValueError):
        plan_file_batches(rows.shape, 11, None, 2, 1, 0)
    for invalid in [-1, 10]:
        rows[0, -1] = invalid
        with pytest.raises(ValueError):
            file_microbatches(rows, [(4,)], 0, 10, torch.device("cpu"))


def test_token_file_rejects_stale_provenance(tmp_path):
    path = tmp_path / "tokens.npy"
    np.save(path, np.zeros((1, 4), dtype=np.int32))
    path.with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_token_file(path, 4)


@pytest.mark.parametrize("ranks", [1, 2])
def test_ragged_rows_pad_to_exact_global_capacity(tmp_path, ranks):
    path = tmp_path / "rows.npz"
    offsets = np.array([0, 3, 8, 12, 18, 25, 28], dtype=np.int64)
    tokens = np.arange(28, dtype=np.int32)
    np.savez(path, tokens=tokens, offsets=offsets)
    rows, _ = load_token_file(path)

    ids, physical, targets, calls = [], 0, 0, []
    for rank in range(ranks):
        layout, widths, (start, stop) = plan_ragged_batches(
            rows,
            global_tokens=None,
            padded_tokens=42,
            microbatches=None,
            microbatch_size=2,
            world_size=ranks,
            rank=rank,
            context=8,
            pad_to_longest=False,
        )
        batches = file_microbatches(
            rows, layout, start, 32, "cpu", widths, pad_token_id=30
        )
        assert sum(len(b.input_ids) for b in batches) == stop - start
        calls.append(len(batches))
        for b in batches:
            assert b.input_ids.shape[1] <= 8
            assert (b.input_ids[~b.loss_mask] == 30).all()
            ids.extend(
                [row[mask].tolist() for row, mask in zip(b.input_ids, b.loss_mask)]
            )
            physical += b.input_ids.numel()
            targets += b.loss_mask[:, 1:].sum().item()
    assert len(set(calls)) == 1
    assert ids == [tokens[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:])]
    assert physical == 42
    assert targets == 28 - 6


@pytest.mark.parametrize(
    "offsets",
    [
        [1, 4, 8],
        [0, 7],
        [0, 4, 3, 8],
        [0, 1, 8],
        [0, 0, 8],
    ],
)
def test_ragged_offsets_must_delimit_complete_rows(tmp_path, offsets):
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(8, dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="offsets"):
        load_token_file(path)


def test_ragged_cli_reports_real_work(tmp_path, monkeypatch):
    from loom.flops import estimate_model_flops
    from loom.models import build_model

    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(12, dtype=np.int32),
        offsets=np.array([0, 3, 8, 12], dtype=np.int64),
    )
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--token-file",
            str(path),
            "--padded-batch-tokens",
            "15",
            "--seq-len",
            "6",
            "--microbatch-size",
            "2",
            "--device",
            "cpu",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report_path),
        ],
    )
    bench.main()
    report = json.loads(report_path.read_text())
    assert (
        report["physical_input_tokens_per_step"] == report["padded_batch_tokens"] == 15
    )
    assert report["real_input_tokens_per_step"] == 12
    assert report["padding_tokens_per_step"] == 3
    assert report["steps"][0]["target_tokens"] == 9
    useful = estimate_model_flops(build_model("tiny-dense", lora_rank=8), [3, 5, 4])
    assert report["mfu"]["global_flops_per_step"]["total"] == useful.total
    assert report["mean"]["input_tokens_per_sec_per_rank"] == pytest.approx(
        12000 / report["mean"]["total_ms"]
    )


def test_padding_can_require_two_cheaper_columns(tmp_path):
    # Three ranks get 3, 2, and 2 sequences. Four spare tokens must pay
    # for two columns of cost two, even though one column of cost three fits.
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(14, dtype=np.int32),
        offsets=np.arange(0, 15, 2, dtype=np.int64),
    )
    rows, _ = load_token_file(path)
    physical = 0
    for rank in range(3):
        layout, widths, _ = plan_ragged_batches(
            rows,
            global_tokens=None,
            padded_tokens=18,
            microbatches=None,
            microbatch_size=3,
            world_size=3,
            rank=rank,
            context=4,
            pad_to_longest=False,
        )
        assert len(layout) == 1
        assert max(widths) <= 4
        physical += len(layout[0]) * widths[0]
    assert physical == 18


@pytest.mark.parametrize("world", [1, 2, 3])
def test_pack_rows_preserves_padding_boundaries_and_equal_ddp_calls(tmp_path, world):
    # The second worker needs more greedy packs than the first one.
    lengths = [2, 3, 2, 3, 3, 6, 5, 6, 2]
    widths = [3, 3, 3, 3, 3, 6, 5, 6, 2]
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    tokens = np.arange(sum(lengths), dtype=np.int32)
    path = tmp_path / "ragged.npz"
    np.savez(path, tokens=tokens, offsets=offsets)
    rows, _ = load_token_file(path)
    seen = []
    calls = []
    capacity = 0
    targets = 0
    for rank in range(world):
        layout, physical, (start, stop) = pack_file_rows(
            lengths, widths, 9, world, rank
        )
        batches = file_microbatches(
            rows, layout, start, 64, "cpu", packed_widths=physical, pad_token_id=63
        )
        calls.append(len(batches))
        assert sum(map(len, layout)) == stop - start
        for batch, actual in zip(batches, layout, strict=True):
            n = batch.input_ids.numel()
            assert n <= 9 and batch.packed.cu_seqlens.dtype == torch.int32
            boundaries = batch.packed.cu_seqlens.tolist()
            assert boundaries[0] == 0 and boundaries[-1] == n
            for a, b, length in zip(
                boundaries[:-1], boundaries[1:], actual, strict=True
            ):
                assert batch.packed.position_ids[0, a:b].tolist() == list(range(b - a))
                assert (
                    not batch.loss_mask[0, a]
                    and batch.loss_mask[0, a + 1 : a + length].all()
                )
                assert not batch.loss_mask[0, a + length : b].any()
                assert (batch.input_ids[0, a + length : b] == 63).all()
                seen.extend(batch.input_ids[0, a : a + length].tolist())
            capacity += n
            targets += batch.loss_mask[:, 1:].sum().item()
    assert calls == [calls[0]] * world
    assert seen == tokens.tolist() and capacity == sum(widths)
    assert targets == sum(lengths) - len(lengths)


@pytest.mark.parametrize(
    ("manifest", "options", "rows", "physical", "capacity"),
    [
        ({"global_batch_tokens": 22}, [], 5, 22, 22),
        ({"padded_batch_tokens": 23, "global_batch_tokens": 22}, [], 5, 23, 23),
        ({"padded_batch_tokens": 22}, ["--microbatches", "4"], 4, 15, None),
        ({"padded_batch_tokens": 22}, ["--global-batch-tokens", "8"], 2, 8, None),
        ({"padded_batch_tokens": 22}, ["--padded-batch-tokens", "21"], 5, 21, 21),
        ({}, [], 4, 15, None),
    ],
)
def test_ragged_manifest_batch_defaults(
    tmp_path, monkeypatch, manifest, options, rows, physical, capacity
):
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(19, dtype=np.int32),
        offsets=np.array([0, 3, 8, 12, 15, 19], dtype=np.int64),
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **manifest}
        )
    )
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.bench",
            "--token-file",
            str(path),
            "--device",
            "cpu",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report_path),
            *options,
        ],
    )
    bench.main()
    report = json.loads(report_path.read_text())
    assert report["sequences_per_step"] == rows
    assert report["physical_input_tokens_per_step"] == physical
    assert report.get("padded_batch_tokens") == capacity
