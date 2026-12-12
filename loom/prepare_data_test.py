from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from loom.prepare_data import main, sample_lengths, select_prefixes, select_windows
from loom.token_file import pack_file_rows


class Tokenizer:
    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        strftime_now: Callable[[str], str],
    ) -> list[int]:
        assert tokenize and not add_generation_prompt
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
def test_stratified_lengths_fill_padded_budget(context_length: int) -> None:
    budget = 1048576
    lengths = sample_lengths(context_length, budget, 42)
    assert lengths == sample_lengths(context_length, budget, 42)
    assert all(512 <= length <= context_length for length in lengths)
    padding = budget - sum(lengths)
    assert 0 <= padding < context_length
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
    packed, widths, _ = pack_file_rows(
        lengths, lengths, 1 << 17, 1, 0, alignment=4, padded_tokens=budget
    )
    assert [n for row in packed for n in row] == lengths
    assert sum(map(sum, widths)) == budget
    assert all(n % 4 == 0 for row in widths for n in row)


def test_cp_ragged_preparation_records_sampling_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "batch.npz"
    messages = conversation("0 " * 300, "1 " * 300)
    records = io.BytesIO(json.dumps([messages] * 4).encode())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loom.prepare_data",
            "--output",
            str(path),
            "--context-length",
            "520",
            "--padded-batch-tokens",
            "2048",
            "--seed",
            "7",
            "--cp",
            "4",
        ],
    )
    with (
        patch("loom.prepare_data.urlopen", return_value=records),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()),
    ):
        main()
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert (metadata["cp"], metadata["document_alignment"]) == (4, 8)
    lengths = sample_lengths(520, 2048, 7, cp=4)
    assert metadata["padding_tokens"] == 2048 - sum(lengths)
    with np.load(path) as batch:
        assert np.diff(batch["offsets"]).tolist() == lengths
        assert batch["tokens"].size == sum(lengths)


@pytest.mark.parametrize(("cp", "budget"), [(0, 2048), (4, 2050)])
def test_cp_sampling_rejects_incompatible_budgets(cp: int, budget: int) -> None:
    with pytest.raises(ValueError, match="CP"):
        sample_lengths(1024, budget, 12, cp=cp)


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
