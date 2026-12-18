import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from loom import bench
from loom._testing import use_small_gpt_oss
from loom.token_file import (
    RaggedRows,
    file_microbatches,
    load_token_file,
    pack_file_rows,
    plan_file_batches,
    plan_packed_batches,
    plan_ragged_batches,
)
from loom.train import ActivationCheckpointing

np = pytest.importorskip("numpy")


def _ragged_rows(lengths: Sequence[int]) -> RaggedRows:
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    return RaggedRows(np.arange(offsets[-1], dtype=np.int32), offsets)


def test_packed_default_is_64k_per_cp_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "batch.npz"
    rows = _ragged_rows([65537])
    np.savez(path, tokens=rows.tokens, offsets=rows.offsets)
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    )
    monkeypatch.setenv("WORLD_SIZE", "2")
    argv = [
        "loom.bench",
        "--model",
        "qwen3-4b",
        "--cp",
        "2",
        "--token-file",
        str(path),
    ]
    for policy in ActivationCheckpointing:
        monkeypatch.setattr(
            sys, "argv", [*argv, "--activation-checkpointing", policy.value]
        )
        args = bench.parse_args()
        with pytest.raises(ValueError, match="--microbatch-tokens 65540"):
            bench.benchmark(args, torch.device("cpu"), 0, 2)
        assert args.pack_tokens == 65536


def test_ordered_file_packing_keeps_source_tokens_and_labels_across_dp() -> None:
    sizes = [3, 6, 5, 4, 3, 5]
    rows = _ragged_rows(sizes)
    offsets = rows.offsets
    slots = [2, 0, 1, 2, 0, 1]
    order = sorted(range(len(sizes)), key=slots.__getitem__)
    layout, widths, _ = plan_ragged_batches(
        rows,
        global_tokens=int(offsets[-1]),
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
        packs, physical, (start, stop), sources_order = plan_packed_batches(
            doc_lengths, widths, 12, 2, rank, document_order=order
        )
        batches = file_microbatches(
            rows,
            packs,
            start,
            32,
            "cpu",
            packed_widths=physical,
            document_order=sources_order,
        )
        sources = iter(order[start:stop])
        for batch, lengths in zip(batches, packs, strict=True):
            assert batch.packed is not None and batch.loss_mask is not None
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_repartitioning_file_preserves_row_ids(tmp_path: Path, device: str) -> None:
    path = tmp_path / "tokens.npy"
    rows = np.arange(32, dtype=np.int32).reshape(8, 4)
    np.save(path, rows)
    array, _ = load_token_file(path, 4)
    assert not isinstance(array, RaggedRows)
    for world_size in (1, 2):
        seen = []
        for rank in range(world_size):
            layout, (start, stop) = plan_file_batches(
                array.shape, 27, None, 2, world_size, rank
            )
            batches = file_microbatches(array, layout, start, 32, torch.device(device))
            ids = torch.cat([b.input_ids for b in batches])
            assert ids.device.type == device
            assert ids.dtype == torch.long
            assert all(b.loss_mask is not None and b.loss_mask.all() for b in batches)
            assert ids.tolist() == rows[start:stop].tolist()
            seen.extend(ids.tolist())
        assert seen == rows[:6].tolist()


@use_small_gpt_oss()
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
            "--model",
            "gpt-oss-20b",
            "--dtype",
            "fp32",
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

    def capture_model_inputs(*args: Any, **kwargs: Any) -> torch.nn.Module:
        model = build_model(*args, **kwargs)
        model.register_forward_pre_hook(
            lambda _, inputs: seen.extend(inputs[0].tolist())
        )
        return model

    monkeypatch.setattr(bench, "build_model", capture_model_inputs)
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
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
        plan_file_batches(rows.shape, None, 2, 2, 1, 0)
    with pytest.raises(ValueError):
        plan_file_batches(rows.shape, 7, None, 2, 2, 0)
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


@use_small_gpt_oss()
def test_ragged_cli_reports_real_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loom.models import build_model
    from loom.train import batch_flop_count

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
            "--model",
            "gpt-oss-20b",
            "--token-file",
            str(path),
            "--global-batch-tokens",
            "12",
            "--seq-len",
            "6",
            "--microbatch-size",
            "2",
            "--dtype",
            "fp32",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report_path),
        ],
    )
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
    report = json.loads(report_path.read_text())
    # The first two rows share a width of five. The final row needs no padding.
    assert report["physical_input_tokens_per_step"] == 14
    assert report["real_input_tokens_per_step"] == 12
    assert report["padding_tokens_per_step"] == 2
    assert report["steps"][0]["target_tokens"] == 9
    useful = batch_flop_count(
        build_model(report["model"], device="cpu", lora_rank=report["lora_rank"]),
        [3, 5, 4],
    )
    assert report["mfu"]["global_flops_per_step"]["total"] == useful.total
    assert report["mean"]["input_tokens_per_sec_per_gpu"] == pytest.approx(
        12000 / report["mean"]["total_ms"]
    )


def test_simultaneous_packs_balance_aligned_documents_and_preserve_targets() -> None:
    # In source order the two large documents cannot share a pack. Pairing
    # each with a short one fits this entire update into one call per rank.
    lengths = [7, 8, 3, 2]
    raw = _ragged_rows(lengths)
    rows = RaggedRows(raw.tokens, raw.offsets, raw.tokens % 2 == 1)
    seen = []
    for rank in range(2):
        layout, widths, (start, _), order = plan_packed_batches(
            lengths, lengths, 13, 2, rank, alignment=4
        )
        assert widths == [(8, 4)] and order is not None
        (batch,) = file_microbatches(
            rows, layout, start, 32, "cpu", packed_widths=widths, document_order=order
        )
        assert batch.loss_mask is not None
        expected = batch.input_ids % 2 == 1
        expected[0, [0, 8]] = False  # The first token of each document has no target.
        assert torch.equal(batch.loss_mask, expected)
        for i, tokens in zip(order, batch.input_ids[0].split(widths[0]), strict=True):
            assert tokens[: lengths[i]].tolist() == list(
                range(raw.offsets[i], raw.offsets[i + 1])
            )
        seen.extend(order)
    assert sorted(seen) == list(range(len(lengths)))


def test_preferred_pack_alignment_preserves_targets_and_budget() -> None:
    lengths = (8193, 8099)
    # Align each CP2 shard to 64 rows only if the original pack still fits.
    rows = _ragged_rows(lengths)
    for cap, expected in ((16512, (8320, 8192)), (16384, (8196, 8100))):
        layout, widths, (start, _), _ = plan_packed_batches(
            lengths, lengths, cap, 1, 0, alignment=4, preferred_alignment=128
        )
        assert layout == [lengths] and widths == [expected]
        (batch,) = file_microbatches(
            rows, layout, start, cap, "cpu", packed_widths=widths
        )
        assert batch.packed is not None and batch.packed.real_lengths == lengths
        assert batch.loss_mask is not None
        actual = batch.input_ids[batch.loss_mask]
        assert torch.equal(
            actual, torch.cat((torch.arange(1, 8193), torch.arange(8194, 16292)))
        )

    # Many short documents would spend more time on padding than exchange.
    short = (13,) * 16
    _, widths, _, _ = plan_packed_batches(
        short, short, 4096, 1, 0, alignment=4, preferred_alignment=128
    )
    assert widths == [(16,) * len(short)]


def test_partial_packs_balance_concurrent_calls_across_dp() -> None:
    # Three greedy packs need four nonempty calls, with six tokens per pack possible.
    lengths = [2] * 6 + [6, 6]
    loads = []
    seen = []
    for rank in range(2):
        layout, widths, (start, stop), order = plan_packed_batches(
            lengths, lengths, 10, 2, rank
        )
        assert order is None  # Already balanced in source order.
        assert start == len(seen)
        seen.extend(n for pack in layout for n in pack)
        assert stop == len(seen)
        assert len(layout) == 2
        loads.append(list(map(sum, widths)))
    assert seen == lengths
    assert all(abs(a - b) <= 2 for a, b in zip(*loads, strict=True))


@pytest.mark.parametrize("world", [1, 2, 3])
def test_pack_rows_preserves_padding_boundaries_and_equal_replica_calls(
    world: int,
) -> None:
    lengths = [2, 3, 2, 3, 3, 6, 5, 6, 2]
    widths = [3, 3, 3, 3, 3, 6, 5, 6, 2]
    rows = _ragged_rows(lengths)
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
            assert batch.packed is not None and batch.loss_mask is not None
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
    assert seen == rows.tokens.tolist() and capacity == sum(widths)
    assert targets == sum(lengths) - len(lengths)


@pytest.mark.parametrize(
    ("manifest", "options", "rows", "tokens"),
    [
        ({"batch_tokens": 22}, [], 5, 19),
        ({"global_batch_tokens": 22}, [], 5, 19),
        ({"padded_batch_tokens": 23}, [], 5, 19),
        ({"batch_tokens": 22}, ["--microbatches", "3"], 3, 12),
        ({"batch_tokens": 22}, ["--global-batch-tokens", "11"], 2, 8),
        ({}, ["--global-batch-tokens", "24"], 5, 19),
        ({}, [], 4, 15),
    ],
)
@use_small_gpt_oss()
def test_ragged_manifest_batch_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest: dict[str, int],
    options: list[str],
    rows: int,
    tokens: int,
) -> None:
    path = tmp_path / "rows.npz"
    np.savez(
        path,
        tokens=np.arange(19, dtype=np.int32),
        offsets=np.array([0, 3, 8, 12, 15, 19], dtype=np.int64),
    )
    if manifest:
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
            "--model",
            "gpt-oss-20b",
            "--token-file",
            str(path),
            "--dtype",
            "fp32",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--output",
            str(report_path),
            *options,
        ],
    )
    bench.benchmark(bench.parse_args(), torch.device("cpu"), 0, 1)
    report = json.loads(report_path.read_text())
    assert report["sequences_per_step"] == rows
    assert report["real_input_tokens_per_step"] == tokens
    assert report["physical_input_tokens_per_step"] == tokens
    assert "padded_batch_tokens" not in report


@pytest.mark.parametrize("dp", [1, 2, 3])
def test_cp_pack_aligns_each_document_and_masks_only_padding_and_boundaries(
    dp: int,
) -> None:
    lengths = [3, 7, 3, 3, 5, 3, 2, 5, 3, 2, 3, 2]
    rows = _ragged_rows(lengths)
    seen, calls, count, targets = [], [], 0, 0
    for rank in range(dp):
        layout, physical, (start, _) = pack_file_rows(
            lengths,
            lengths,
            17,
            dp,
            rank,
            alignment=4,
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
            assert batch.packed is not None and batch.loss_mask is not None
            assert batch.packed.position_ids.max() < 7
            count += n
            targets += batch.loss_mask.sum().item()
    assert seen == rows.tokens.tolist()
    assert count == sum(n + (-n % 4) for n in lengths)
    assert calls.count(calls[0]) == dp
    assert targets == sum(lengths) - len(lengths)


def test_packing_rejects_oversized_documents_and_impossible_call_counts() -> None:
    with pytest.raises(ValueError, match="longest document"):
        pack_file_rows([9], [9], 11, 1, 0, alignment=4)
    with pytest.raises(ValueError, match="equal nonempty"):
        pack_file_rows([6] * 3, [6] * 3, 10, 2, 0)


def test_packed_pad_to_longest_applies_before_cp_alignment() -> None:
    lengths = [3, 5, 4]
    _, widths, _ = plan_ragged_batches(
        _ragged_rows(lengths),
        global_tokens=None,
        microbatches=None,
        microbatch_size=1,
        world_size=1,
        rank=0,
        context=5,
        pad_to_longest=True,
    )
    assert widths == [5, 5, 5]
    docs, physical, _ = pack_file_rows(lengths, widths, 12, 1, 0, alignment=4)
    assert docs == [(3,), (5,), (4,)]
    assert physical == [(8,), (8,), (8,)]


@pytest.mark.parametrize("pad_to_longest", [False, True])
def test_sorted_dense_rows_preserve_source_order_and_aligned_widths(
    pad_to_longest: bool,
) -> None:
    rows = _ragged_rows([3, 5, 3, 7, 4, 2, 3])
    order = [0, 6, 1, 2, 3, 4, 5]
    seen = []
    for rank in range(2):
        layout, widths, (start, stop) = plan_ragged_batches(
            rows,
            global_tokens=None,
            microbatches=None,
            microbatch_size=2,
            world_size=2,
            rank=rank,
            context=7,
            row_alignment=4,
            pad_to_longest=pad_to_longest,
            document_order=order,
        )
        assert len(layout) == 2 and sum(map(len, layout)) == stop - start
        assert widths == ([8, 8] if pad_to_longest else [[4, 8], [8, 4]][rank])
        batches = file_microbatches(
            rows,
            layout,
            start,
            100,
            "cpu",
            widths,
            pad_token_id=99,
            position_limit=7,
            document_order=order,
        )
        for batch, width in zip(batches, widths, strict=True):
            assert batch.input_ids.size(1) == min(width, 7)
            assert batch.loss_mask is not None
            assert (batch.input_ids[~batch.loss_mask] == 99).all()
            seen.extend(batch.input_ids[batch.loss_mask].tolist())
    assert seen == [
        i for doc in order for i in range(rows.offsets[doc], rows.offsets[doc + 1])
    ]
