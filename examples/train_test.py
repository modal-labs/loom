from __future__ import annotations

import argparse

import pytest

from examples.train import _training_defaults
from loom.cli import add_checkpoint_arguments
from loom.train import ActivationCheckpointing


@pytest.mark.parametrize(
    ("cp", "budget", "policy", "expected_tokens"),
    [
        (1, None, None, 65536),
        (2, None, None, 131072),
        (2, 262144, None, 262144),
        (2, None, "moe_bf16", 98304),
        (2, None, "layer", 262144),
    ],
)
def test_sft_activation_policy_and_packing(
    cp: int,
    budget: int | None,
    policy: str | None,
    expected_tokens: int,
) -> None:
    parser = argparse.ArgumentParser()
    add_checkpoint_arguments(parser)
    args = parser.parse_args(["--activation-checkpointing", policy] if policy else [])
    args.context_length = 32768
    args.batch_tokens = 1 << 20
    args.pack_tokens = budget
    _training_defaults(args, cp)
    assert args.pack_tokens == expected_tokens
    assert args.activation_checkpointing is ActivationCheckpointing(
        policy or "moe_mxfp8"
    )
