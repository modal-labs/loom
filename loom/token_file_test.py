import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from loom import bench
from loom.token_file import (
    RaggedRows,
    file_microbatches,
    load_token_file,
    pack_file_rows,
    plan_file_batches,
    plan_ragged_batches,
)

np = pytest.importorskip("numpy")


def test_ordered_file_packing_keeps_source_tokens_and_labels_across_dp() -> None:
    sizes = [3, 6, 5, 4, 3, 5]
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    rows = RaggedRows(np.arange(offsets[-1], dtype=np.int32), offsets)
    slots = [2, 0, 1, 2, 0, 1]
    order = sorted(range(len(sizes)), key=slots.__getitem__)
    layout, widths, _ = plan_ragged_batches(
        rows,
        global_tokens=int(offsets[-1]),
        padded_tokens=None,
        microbatches=1,
        microbatch_size=1,
        world_size=1,
        rank=0,
        context=8,
        pad_to_longest=False,
        document_order=order,
    )
    doc_lengths = [n for pack in layout for n in pack]
    recovered = []
    for rank in range(2):
        packs, physical, (start, stop) = pack_file_rows(
            doc_lengths, widths, 12, 2, rank
        )
        batches = file_microbatches(
            rows, packs, start, 32, "cpu", packed_widths=physical, document_order=order
        )
        sources = iter(order[start:stop])
        for batch, lengths in zip(batches, packs, strict=True):
            for n, tokens, mask in zip(
                lengths,
                batch.input_ids[0].split(batch.packed.physical_lengths),
                batch.loss_mask[0].split(batch.packed.physical_lengths),
                strict=True,
            ):
                source = next(sources)
                assert tokens[:n].tolist() == list(
                    range(offsets[source], offsets[source + 1])
                )
                assert mask[:n].tolist() == [False, *([True] * (n - 1))]
                assert not mask[n:].any()
                recovered.append(source)
    assert recovered == [1, 4, 2, 5, 0, 3]


def test_repartitioning_file_preserves_row_ids(tmp_path: Path) -> None:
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


def test_token_file_cli_trains_on_corpus_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    def capture_model_inputs(*args: object, **kwargs: object) -> torch.nn.Module:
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


def test_token_file_validates_shape_row_count_and_token_range(tmp_path: Path) -> None:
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


def test_token_file_rejects_stale_provenance(tmp_path: Path) -> None:
    path = tmp_path / "tokens.npy"
    np.save(path, np.zeros((1, 4), dtype=np.int32))
    path.with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_token_file(path, 4)


@pytest.mark.parametrize("ranks", [1, 2])
def test_ragged_rows_pad_to_exact_global_capacity(tmp_path: Path, ranks: int) -> None:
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
def test_ragged_offsets_must_delimit_complete_rows(
    tmp_path: Path, offsets: Sequence[int]
) -> None:
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(8, dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="offsets"):
        load_token_file(path)


def test_ragged_cli_reports_real_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    useful = estimate_model_flops(
        build_model("tiny-dense", lora_rank=report["lora_rank"]), [3, 5, 4]
    )
    assert report["mfu"]["global_flops_per_step"]["total"] == useful.total
    assert report["mean"]["input_tokens_per_sec_per_rank"] == pytest.approx(
        12000 / report["mean"]["total_ms"]
    )


def test_padding_can_require_two_cheaper_columns(tmp_path: Path) -> None:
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
def test_pack_rows_preserves_padding_boundaries_and_equal_ddp_calls(
    tmp_path: Path, world: int
) -> None:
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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest: dict[str, int],
    options: list[str],
    rows: int,
    physical: int,
    capacity: int | None,
) -> None:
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


@pytest.mark.parametrize("dp", [1, 2, 3])
def test_cp_pack_aligns_every_document_and_preserves_global_budget(
    tmp_path: Path, dp: int
) -> None:
    lengths = [3, 7, 3, 3, 5, 3, 2, 5, 3, 2, 3, 2]
    tokens = np.arange(sum(lengths), dtype=np.int32)
    path = tmp_path / "odd.npz"
    np.savez(path, tokens=tokens, offsets=np.cumsum([0, *lengths], dtype=np.int64))
    rows, _ = load_token_file(path)
    document_rows, widths, _ = plan_ragged_batches(
        rows,
        global_tokens=None,
        padded_tokens=64,
        microbatches=1,
        microbatch_size=1,
        world_size=1,
        rank=0,
        context=7,
        pad_to_longest=False,
        defer_packed_padding=True,
    )
    assert [d[0] for d in document_rows] == widths == lengths
    seen, calls, count, targets = [], [], 0, 0
    for rank in range(dp):
        layout, physical, (start, _) = pack_file_rows(
            lengths,
            widths,
            17,
            dp,
            rank,
            alignment=4,
            padded_tokens=64,
        )
        batches = file_microbatches(
            rows,
            layout,
            start,
            100,
            "cpu",
            pad_token_id=99,
            packed_widths=physical,
            position_limit=7,
        )
        calls.append(len(batches))
        for real, sizes, batch in zip(layout, physical, batches, strict=True):
            n = batch.input_ids.numel()
            assert n % 4 == 0 and n <= 17
            for length, doc in zip(real, batch.input_ids[0].split(sizes), strict=True):
                assert len(doc) % 4 == 0 and len(doc) >= length
                seen.extend(doc[:length].tolist())
                assert doc[length:].eq(99).all()
            assert batch.packed.position_ids.max() < 7
            count += n
            targets += batch.loss_mask.sum().item()
    assert seen == tokens.tolist() and count == 64
    assert calls.count(calls[0]) == dp
    assert targets == sum(lengths) - len(lengths)


def test_cp_pack_accounts_for_alignment_of_every_document_before_packing() -> None:
    lengths = [2, 2, 3, 9]
    with pytest.raises(ValueError, match="aligned documents require 24"):
        pack_file_rows(lengths, lengths, 12, 1, 0, alignment=4, padded_tokens=16)
    layout, widths, span = pack_file_rows(
        lengths, lengths, 12, 1, 0, alignment=4, padded_tokens=24
    )
    assert layout == [(2, 2, 3), (9,)] and span == (0, 4)
    assert widths == [(4, 4, 4), (12,)]
    assert pack_file_rows(lengths, lengths, 12, 1, 0, alignment=4)[1] == widths


def test_cp_pack_preserves_aligned_layout_and_rejects_impossible_budget() -> None:
    lengths = [8] * 12
    for rank in range(2):
        assert pack_file_rows(lengths, lengths, 16, 2, rank) == pack_file_rows(
            lengths, lengths, 16, 2, rank, alignment=8, padded_tokens=96
        )
    with pytest.raises(ValueError, match="multiple of 4"):
        pack_file_rows([3, 6], [3, 6], 12, 1, 0, alignment=4, padded_tokens=9)
    with pytest.raises(ValueError, match="increase --padded-batch-tokens"):
        pack_file_rows([7, 5], [7, 5], 8, 1, 0, alignment=4, padded_tokens=12)


def test_aligned_pack_keeps_pad_to_longest_floor_and_spends_physical_budget_once(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(12, dtype=np.int32),
        offsets=np.array([0, 3, 8, 12], dtype=np.int64),
    )
    rows, _ = load_token_file(path)
    layout, widths, _ = plan_ragged_batches(
        rows,
        global_tokens=None,
        padded_tokens=24,
        microbatches=1,
        microbatch_size=1,
        world_size=1,
        rank=0,
        context=5,
        pad_to_longest=True,
        defer_packed_padding=True,
    )
    lengths = [d[0] for d in layout]
    assert lengths == [3, 5, 4] and widths == [5, 5, 5]
    docs, physical, _ = pack_file_rows(
        lengths,
        widths,
        12,
        1,
        0,
        alignment=4,
        padded_tokens=24,
        keep_doc_padding=True,
    )
    assert docs == [(3,), (5,), (4,)] and physical == [(8,), (8,), (8,)]
    assert (
        pack_file_rows(lengths, widths, 12, 1, 0, alignment=4, keep_doc_padding=True)[1]
        == physical
    )


@pytest.mark.parametrize("pad_to_longest", [False, True])
@pytest.mark.parametrize("budget", [48, 56])
def test_dense_cp_rows_budget_and_learned_positions(
    tmp_path: Path, pad_to_longest: bool, budget: int
) -> None:
    path = tmp_path / "rows.npz"
    lengths = [3, 5, 3, 7, 4, 2, 3]
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    np.savez(path, tokens=np.arange(sum(lengths), dtype=np.int32), offsets=offsets)
    rows, _ = load_token_file(path)
    seen = []
    physical = 0
    for rank in range(3):
        layout, widths, (start, _) = plan_ragged_batches(
            rows,
            global_tokens=None,
            padded_tokens=budget,
            microbatches=1,
            microbatch_size=3,
            world_size=3,
            rank=rank,
            context=7,
            row_alignment=4,
            pad_to_longest=pad_to_longest,
        )
        batches = file_microbatches(
            rows, layout, start, 100, "cpu", widths, position_limit=7
        )
        for batch, width in zip(batches, widths, strict=True):
            prepared_width = batch.input_ids.shape[1]
            assert prepared_width <= 7
            assert width == prepared_width + (-prepared_width) % 4
            seen.extend(batch.input_ids[batch.loss_mask].tolist())
            physical += batch.input_ids.shape[0] * width
    assert seen == list(range(sum(lengths))) and physical == budget


@pytest.mark.parametrize(
    ("budget", "error"),
    [(19, "multiple of 4"), (16, "cannot place"), (8, "over --padded-batch-tokens")],
)
def test_dense_cp_rows_reject_unplaceable_padding(
    tmp_path: Path, budget: int, error: str
) -> None:
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(9, dtype=np.int32),
        offsets=np.array([0, 3, 6, 9], dtype=np.int64),
    )
    rows, _ = load_token_file(path)
    with pytest.raises(ValueError, match=error):
        plan_ragged_batches(
            rows,
            global_tokens=None,
            padded_tokens=budget,
            microbatches=1,
            microbatch_size=3,
            world_size=1,
            rank=0,
            context=7,
            row_alignment=4,
            pad_to_longest=False,
        )


@pytest.mark.parametrize(
    ("lengths", "order", "dp", "alignment", "budget"),
    [
        ([2, 2, 8, 8], [0, 2, 1, 3], 1, 1, 20),
        ([3, 3, 7, 7] * 2, [0, 2, 5, 7, 1, 3, 4, 6], 2, 4, 48),
        ([2, 2, 2, 8, 8, 8, 8], [0, 3, 4, 1, 2, 5, 6], 2, 1, 38),
    ],
)
def test_sorted_dense_rows_respect_exact_file_budget(
    lengths: list[int], order: list[int], dp: int, alignment: int, budget: int
) -> None:
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    rows = RaggedRows(np.arange(offsets[-1], dtype=np.int32), offsets)
    tokens = []
    calls = []
    physical = 0
    for rank in range(dp):
        layout, widths, (start, _) = plan_ragged_batches(
            rows,
            global_tokens=None,
            padded_tokens=budget,
            microbatches=1,
            microbatch_size=2,
            world_size=dp,
            rank=rank,
            context=8,
            pad_to_longest=False,
            row_alignment=alignment,
            document_order=order,
        )
        assert max(map(len, layout)) <= 2
        assert all(w % alignment == 0 for w in widths)
        batches = file_microbatches(
            rows, layout, start, 100, "cpu", widths, document_order=order
        )
        calls.append(len(batches))
        for batch in batches:
            physical += batch.input_ids.numel()
            tokens.extend(batch.input_ids[batch.loss_mask].tolist())
    assert physical == budget
    assert len(set(calls)) == 1
    assert tokens == [i for doc in order for i in range(offsets[doc], offsets[doc + 1])]
