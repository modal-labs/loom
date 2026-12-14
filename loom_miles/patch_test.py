from __future__ import annotations

import argparse

from loom_miles.patch import _MEGATRON_FORWARD_OPTIONS, _scoring_pass_blockers


def _megatron_blockers(args: argparse.Namespace) -> list[str]:
    """The shape of Miles' check: refuse other backends, then read Megatron options."""
    if args.train_backend != "megatron":
        return ["--skip-actor-forward-only only supports --train-backend megatron"]
    blockers = []
    if args.hidden_dropout or args.attention_dropout or args.lora_dropout:
        blockers.append("dropout makes the two forwards differ")
    if args.moe_input_jitter_eps or args.moe_router_force_load_balancing:
        blockers.append("the router makes the two forwards differ")
    if args.moe_router_force_biased is not None:
        blockers.append("the router is biased")
    if "sinkhorn" in args.moe_router_load_balancing_type:
        blockers.append("sinkhorn routing is stochastic")
    if args.num_steps_per_rollout not in (None, 1):
        blockers.append("requires exactly one optimizer step per rollout")
    return blockers


def _loom_args(**overrides: object) -> argparse.Namespace:
    # Loom parses Miles' FSDP options, which carry no Megatron model flags.
    options = {"train_backend": "fsdp", "lora_dropout": 0.0, "num_steps_per_rollout": 1}
    return argparse.Namespace(**{**options, **overrides})


def test_loom_run_passes_the_megatron_forward_checks() -> None:
    args = _loom_args()
    assert _megatron_blockers(args) != []
    assert _scoring_pass_blockers(args, _megatron_blockers) == []
    # The caller's namespace keeps the backend that Miles dispatches on.
    assert args.train_backend == "fsdp"
    assert not _MEGATRON_FORWARD_OPTIONS.keys() & vars(args).keys()


def test_backend_independent_blockers_still_apply() -> None:
    (blocker,) = _scoring_pass_blockers(
        _loom_args(num_steps_per_rollout=2), _megatron_blockers
    )
    assert "one optimizer step" in blocker


def test_parsed_options_take_precedence_over_neutral_defaults() -> None:
    args = _loom_args(moe_router_load_balancing_type="sinkhorn")
    assert _scoring_pass_blockers(args, _megatron_blockers) == [
        "sinkhorn routing is stochastic"
    ]


def test_unclassified_option_keeps_the_scoring_pass() -> None:
    def newer_miles(args: argparse.Namespace) -> list[str]:
        return ["stochastic depth"] if args.stochastic_depth else []

    (blocker,) = _scoring_pass_blockers(_loom_args(), newer_miles)
    assert "could not be checked" in blocker and "stochastic_depth" in blocker
