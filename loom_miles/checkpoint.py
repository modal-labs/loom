"""Loom training state with Miles' rollout metadata and checkpoint tracker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from miles.backends.fsdp_utils import checkpoint as miles
from miles.backends.training_utils.checkpoint.tracker import (
    CHECKPOINT_TRACKER_FILENAME,
    read_checkpoint_tracker_iteration,
)

from loom.training_state import TrainingLoadPlanner, TrainingState


def save(actor: Any, rollout_id: int) -> None:
    root = Path(actor.args.backend.save).expanduser()
    iteration = rollout_id + 1
    directory = root / f"iter_{iteration:07d}"
    state = TrainingState(actor.model, actor.optimizer, actor.global_step)
    dcp.save(
        {"train": state, "scheduler": actor.lr_scheduler},
        checkpoint_id=directory / "loom",
    )
    if dist.get_rank() == 0:
        metadata = {
            "iteration": iteration,
            "rollout_id": rollout_id,
            "next_rollout_id": iteration,
            "global_step": actor.global_step,
            "micro_step": actor.micro_step,
            "run_seed": actor.runner.run_seed,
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
    train = state.model_state_dict() if backend.no_load_optim else state.state_dict()
    dcp.load(
        {"train": train, "scheduler": actor.lr_scheduler},
        checkpoint_id=directory / "loom",
        planner=TrainingLoadPlanner(),
    )
    state.load_state_dict(train)
    miles.finalize_load(actor, {"metadata": metadata, "iteration": iteration})
    # Older checkpoints only stored per-rank PyTorch RNG snapshots.
    if not backend.no_load_rng and "run_seed" in metadata:
        actor.runner.run_seed = metadata["run_seed"]
    actor.runner.micro_step = actor.micro_step
