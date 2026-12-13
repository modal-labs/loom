"""Loom training state with Miles' rollout metadata and checkpoint tracker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from miles.backends.fsdp_utils import checkpoint as miles
from miles.backends.training_utils.checkpoint.tracker import (
    CHECKPOINT_TRACKER_FILENAME,
    read_checkpoint_tracker_iteration,
)

from loom.training_state import TrainingState


def _rng() -> dict[str, torch.Tensor]:
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def save(actor: Any, rollout_id: int) -> None:
    root = Path(actor.args.backend.save).expanduser()
    iteration = rollout_id + 1
    directory = root / f"iter_{iteration:07d}"
    state = TrainingState(actor.model, actor.optimizer, actor.global_step)
    dcp.save(
        {
            "train": state,
            "scheduler": actor.lr_scheduler,
            "rng": {str(dist.get_rank()): _rng()},
        },
        checkpoint_id=directory / "loom",
    )
    if dist.get_rank() == 0:
        metadata = {
            "iteration": iteration,
            "rollout_id": rollout_id,
            "next_rollout_id": iteration,
            "global_step": actor.global_step,
            "micro_step": actor.micro_step,
            "world_size": dist.get_world_size(),
        }
        (directory / "meta.json").write_text(json.dumps(metadata))
        tracker = root / CHECKPOINT_TRACKER_FILENAME
        tmp = tracker.with_suffix(".tmp")
        tmp.write_text(str(iteration))
        tmp.replace(tracker)
    dist.barrier()


def load(actor: Any) -> None:
    backend = actor.args.backend
    if not backend.load:
        miles.finalize_load(actor, None)
        return
    root = Path(backend.load).expanduser()
    iteration = backend.ckpt_step
    if iteration is None:
        iteration = read_checkpoint_tracker_iteration(root)
    if iteration is None:
        raise RuntimeError(f"No Miles checkpoint tracker at {root}")
    directory = root / f"iter_{iteration:07d}"
    metadata = json.loads((directory / "meta.json").read_text())
    state = TrainingState(actor.model, actor.optimizer)
    if backend.no_load_rng:
        state.rounding_rng = state.fsdp_rounding_rng = None
    elif metadata["world_size"] != dist.get_world_size():
        raise ValueError("Resuming per-rank RNG requires the saved world size")

    train = state.state_dict()
    # Drop the destination keys so DCP skips reading the corresponding data.
    if backend.no_load_optim:
        optimizer = train.pop("optimizer")
    payload = {"train": train, "scheduler": actor.lr_scheduler}
    if not backend.no_load_rng:
        payload["rng"] = {str(dist.get_rank()): _rng()}
    dcp.load(payload, checkpoint_id=directory / "loom")
    if backend.no_load_optim:
        train["optimizer"] = optimizer
    state.load_state_dict(train)
    if not backend.no_load_rng:
        rng = payload["rng"][str(dist.get_rank())]
        torch.set_rng_state(rng["torch"])
        if "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"])
    miles.finalize_load(actor, {"metadata": metadata, "iteration": iteration})
