"""Miles checkpoint boundaries with global expert axes for EP models."""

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


def _rounding_path(directory: Path) -> Path:
    return directory / f"loom_rounding_{dist.get_rank()}.json"


def _rng() -> dict[str, torch.Tensor]:
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def save(actor: Any, rollout_id: int) -> None:
    root = Path(actor.args.backend.save).expanduser()
    iteration = rollout_id + 1
    directory = root / f"iter_{iteration:07d}"
    if actor.model.expert_parallel is None:
        # Miles saves Torch's RNG. Persist the separate Philox cursor before
        # Miles publishes the new iteration in its checkpoint tracker.
        if (rng := actor.model.rounding_rng) is not None:
            directory.mkdir(parents=True, exist_ok=True)
            _rounding_path(directory).write_text(json.dumps(rng.state_dict()))
        miles.save(actor, rollout_id)
        return

    # Miles treats plain parameters as replicas. TrainingState supplies the
    # global expert offsets for both weights and Adam moments, plus SR cursors.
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


def _load_experts(actor: Any) -> dict:
    backend = actor.args.backend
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
    return {"metadata": metadata, "iteration": iteration}


def load(actor: Any) -> None:
    backend = actor.args.backend
    if backend.load and actor.model.expert_parallel is not None:
        payload = _load_experts(actor)
    else:
        payload = miles.load(actor)
        if backend.load and payload is None:
            raise RuntimeError(
                f"Could not restore Miles checkpoint from {backend.load}"
            )
        rng = actor.model.rounding_rng
        if payload and rng is not None and not backend.no_load_rng:
            if payload["metadata"]["world_size"] != dist.get_world_size():
                raise ValueError(
                    "Resuming stochastic rounding requires the saved world size"
                )
            directory = (
                Path(backend.load).expanduser() / f"iter_{payload['iteration']:07d}"
            )
            rng.load_state_dict(json.loads(_rounding_path(directory).read_text()))
    miles.finalize_load(actor, payload)
