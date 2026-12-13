from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from examples.prepare_data import main, sample_lengths, select_prefixes, select_windows
from loom.token_file import pack_file_rows


class Tokenizer:
    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        tokenize: bool,
        return_dict: bool,
        add_generation_prompt: bool,
        strftime_now: Callable[[str], str],
    ) -> list[int]:
        assert tokenize and not return_dict and not add_generation_prompt
        assert strftime_now("%Y-%m-%d") == "2025-08-05"
        assert [m["role"] for m in messages] == ["user", "assistant"]
        return [int(token) for m in messages for token in m["content"].split()]


def conversation(*values: str) -> dict[str, list[dict[str, str]]]:
    return {
        "conversations": [
            {"from": role, "value": content}
            for role, content in zip(("human", "gpt"), values, strict=True)
        ]
    }


def test_windows_stay_in_conversation_and_stop_at_budget() -> None:
    rows = [
        conversation("10 11", "12"),
        conversation("20 21 22", "23 24 25"),
        {"conversations": [{"from": "gpt", "value": "99"}]},
        conversation("30 31 32 33", "34 35 36 37 38 39 40 41"),
    ]
    windows, source_rows = select_windows(rows, Tokenizer(), seq_len=4, sequences=3)
    assert source_rows == [1, 3]
    assert windows.dtype == np.dtype("<i4")
    assert windows.tolist() == [[20, 21, 22, 23], [30, 31, 32, 33], [34, 35, 36, 37]]


def test_short_conversations_cannot_be_joined_to_meet_budget() -> None:
    rows = [conversation("1", "2 3"), conversation("4 5", "6")]
    with pytest.raises(ValueError, match="Source exhausted after 0 of 1"):
        select_windows(rows, Tokenizer(), seq_len=4, sequences=1)


@pytest.mark.parametrize("context_length", [512, 513, 8192, 32768])
def test_stratified_lengths_stop_at_batch_ceiling(context_length: int) -> None:
    budget = 1048576
    lengths = sample_lengths(context_length, budget, 42)
    assert lengths == sample_lengths(context_length, budget, 42)
    assert all(512 <= length <= context_length for length in lengths)
    assert 0 <= budget - sum(lengths) < context_length
    if context_length >= 8192:
        counts, _ = np.histogram(lengths, bins=8, range=(512, context_length + 1))
        assert max(counts) - min(counts) <= 2
        assert lengths != sample_lengths(context_length, budget, 123)


def test_cp2_canonical_batch_fits_packed_trainer_budget() -> None:
    budget = 1 << 20
    original = sample_lengths(8192, budget, 12)
    assert len(original) == 240 and sum(original) == 1_048_303
    assert sum(n + (-n % 4) for n in original) == budget + 100
    lengths = sample_lengths(8192, budget, 12, cp=2)
    assert lengths == original[:-1]
    packed, widths, _ = pack_file_rows(lengths, lengths, 1 << 17, 1, 0, alignment=4)
    assert [n for row in packed for n in row] == lengths
    assert [n for row in widths for n in row] == [n + (-n % 4) for n in lengths]
    assert sum(map(sum, widths)) < budget


def test_cp2_packs_whole_documents_before_partitioning_across_dp() -> None:
    # An equal document split needs three calls on one rank and two on the other.
    budget, cap = 1 << 20, 1 << 18
    lengths = sample_lengths(8192, budget, 43, cp=2)
    cursor = 0
    loads = []
    for rank in range(2):
        layout, widths, (start, stop) = pack_file_rows(
            lengths, lengths, cap, 2, rank, alignment=4
        )
        assert start == cursor
        assert [n for pack in layout for n in pack] == lengths[start:stop]
        assert len(layout) == 2
        loads.append(list(map(sum, widths)))
        cursor = stop
    assert cursor == len(lengths)
    assert loads == [[261_132, 261_264], [260_892, 260_268]]
    assert sum(map(sum, loads)) == 1_043_556


@pytest.mark.parametrize(
    ("option", "cp", "alignment"),
    [("--batch-tokens", 4, 8), ("--global-batch-tokens", 1, 1)],
)
def test_cp_ragged_preparation_records_sampling_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    cp: int,
    alignment: int,
) -> None:
    path = tmp_path / "batch.npz"
    budget = 2050
    messages = conversation("0 " * 300, "1 " * 300)
    records = io.BytesIO(json.dumps([messages] * 4).encode())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "examples.prepare_data",
            "--output",
            str(path),
            "--context-length",
            "520",
            option,
            str(budget),
            "--seed",
            "7",
            "--cp",
            str(cp),
        ],
    )
    with (
        patch("examples.prepare_data.urlopen", return_value=records),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()),
    ):
        main()
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert (metadata["cp"], metadata["document_alignment"]) == (cp, alignment)
    lengths = sample_lengths(520, budget, 7, cp=cp)
    assert metadata["batch_tokens"] == budget
    assert metadata["real_input_tokens"] == sum(lengths)
    assert metadata["padding_tokens"] == sum(-n % alignment for n in lengths)
    assert metadata["real_input_tokens"] + metadata["padding_tokens"] < budget
    assert "padded_batch_tokens" not in metadata
    with np.load(path) as batch:
        assert np.diff(batch["offsets"]).tolist() == lengths
        assert batch["tokens"].size == sum(lengths)


def test_cp_sampling_requires_a_positive_degree_and_room_for_one_document() -> None:
    with pytest.raises(ValueError, match="CP degree"):
        sample_lengths(1024, 2048, 12, cp=0)
    with pytest.raises(ValueError, match="CP-aligned document"):
        sample_lengths(512, 512, 12, cp=3)


def test_ragged_prefixes_stay_in_source_rows_and_follow_schedule() -> None:
    rows = [
        conversation("10", "11"),
        conversation("20 21", "22 23 24 25"),
        conversation("30 31", "32 33"),
        conversation("40 41", "42 43 44 45 46"),
    ]
    tokens, offsets, source_rows = select_prefixes(rows, Tokenizer(), [4, 7, 5])
    assert offsets.dtype == np.dtype("<i8") and tokens.dtype == np.dtype("<i4")
    assert offsets.tolist() == [0, 4, 11, 16]
    assert tokens.tolist() == [
        30,
        31,
        32,
        33,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        20,
        21,
        22,
        23,
        24,
    ]
    assert source_rows == [2, 3, 1]
    with pytest.raises(ValueError, match="1 requested lengths still unfilled"):
        select_prefixes(rows, Tokenizer(), [8, 7])
