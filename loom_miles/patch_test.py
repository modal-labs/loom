from __future__ import annotations

import argparse
import warnings

import pytest

from loom_miles.patch import _MIN_MICROBATCH_TOKENS, _warn_small_microbatch


def _config(**options: object) -> argparse.Namespace:
    return argparse.Namespace(**{"use_dynamic_batch_size": True, **options})


def test_small_token_budget_warns() -> None:
    with pytest.warns(UserWarning, match="--max-tokens-per-gpu 8192"):
        _warn_small_microbatch(_config(max_tokens_per_gpu=8192))


@pytest.mark.parametrize(
    "options",
    [
        {"max_tokens_per_gpu": _MIN_MICROBATCH_TOKENS},
        # Fixed sample counts say nothing about tokens per microbatch.
        {"use_dynamic_batch_size": False, "max_tokens_per_gpu": None},
    ],
)
def test_other_budgets_stay_quiet(options: dict[str, object]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_small_microbatch(_config(**options))
