from __future__ import annotations

import argparse

import pytest

from loom_miles.patch import _warn_small_microbatch


def test_small_token_budget_warns() -> None:
    config = argparse.Namespace(use_dynamic_batch_size=True, max_tokens_per_gpu=8192)
    with pytest.warns(UserWarning, match="--max-tokens-per-gpu 8192"):
        _warn_small_microbatch(config)
