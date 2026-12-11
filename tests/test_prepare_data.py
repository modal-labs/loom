import numpy as np
import pytest

from loom.prepare_data import sample_lengths, select_prefixes, select_windows


class Tokenizer:
    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, strftime_now
    ):
        assert tokenize and not add_generation_prompt
        assert strftime_now("%Y-%m-%d") == "2025-08-05"
        assert [m["role"] for m in messages] == ["user", "assistant"]
        return [int(token) for m in messages for token in m["content"].split()]


def conversation(*values):
    return {
        "conversations": [
            {"from": role, "value": content}
            for role, content in zip(("human", "gpt"), values, strict=True)
        ]
    }


def test_windows_stay_in_conversation_and_stop_at_budget():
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


def test_short_conversations_cannot_be_joined_to_meet_budget():
    rows = [conversation("1", "2 3"), conversation("4 5", "6")]
    with pytest.raises(ValueError, match="Source exhausted after 0 of 1"):
        select_windows(rows, Tokenizer(), seq_len=4, sequences=1)


@pytest.mark.parametrize("context_length", [512, 513, 8192, 32768])
def test_stratified_lengths_fill_padded_budget(context_length):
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


def test_ragged_prefixes_stay_in_source_rows_and_follow_schedule():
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
