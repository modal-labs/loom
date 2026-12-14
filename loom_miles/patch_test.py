from __future__ import annotations

import argparse
import warnings

import pytest

from loom_miles.patch import _scoring_pass_blockers, _warn_small_microbatch


def _megatron_blockers(args: argparse.Namespace) -> list[str]:
    if args.train_backend != "megatron":
        return ["megatron only"]
    blockers = []
    if args.hidden_dropout or "sinkhorn" in args.moe_router_load_balancing_type:
        blockers.append("stochastic forward")
    if args.num_steps_per_rollout != 1:
        blockers.append("one optimizer step")
    return blockers


def test_loom_run_passes_the_megatron_checks() -> None:
    args = argparse.Namespace(train_backend="fsdp", num_steps_per_rollout=1)
    assert _scoring_pass_blockers(args, _megatron_blockers) == []
    args.num_steps_per_rollout = 2
    assert _scoring_pass_blockers(args, _megatron_blockers) == ["one optimizer step"]


def test_unclassified_option_keeps_the_scoring_pass() -> None:
    (blocker,) = _scoring_pass_blockers(
        argparse.Namespace(), lambda args: [args.stochastic_depth]
    )
    assert "stochastic_depth" in blocker


def test_small_token_budget_warns_with_expert_parallelism() -> None:
    config = argparse.Namespace(use_dynamic_batch_size=True, max_tokens_per_gpu=8192)
    with pytest.warns(UserWarning, match="--max-tokens-per-gpu 8192"):
        _warn_small_microbatch(config, ep=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_small_microbatch(config, ep=1)
