"""Process helpers for the colocated distributed tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import cache


@cache
def preload_cpu_workers() -> None:
    """Start one interpreter for fresh CPU ranks without forking pytest."""
    if sys.platform == "linux":
        from multiprocessing import forkserver, set_forkserver_preload

        set_forkserver_preload(
            [
                "torch.distributed.checkpoint",
                "transformers.models.gpt_oss.modeling_gpt_oss",
                "loom.models",
                "pytest",
            ]
        )
        forkserver.ensure_running()


def _cpu_worker(
    rank: int, worker: Callable[..., None], args: tuple[object, ...]
) -> None:
    # DCP can otherwise create CUDA streams even for CPU checkpoints.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    worker(rank, *args)


def run_cpu_workers(
    worker: Callable[..., None], *args: object, nprocs: int = 2
) -> None:
    import torch.multiprocessing as mp

    preload_cpu_workers()
    method = "forkserver" if sys.platform == "linux" else "spawn"
    mp.start_processes(_cpu_worker, (worker, args), nprocs=nprocs, start_method=method)
