"""Model and process helpers for colocated tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from transformers import GptOssConfig

    from loom.models.gpt_oss import GptOssLM


def small_gpt_oss_config() -> GptOssConfig:
    """Exercise both attention patterns without allocating a full checkpoint."""
    from transformers import GptOssConfig

    return GptOssConfig(
        num_hidden_layers=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=64,
        vocab_size=512,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=None,
        eos_token_id=None,
        use_cache=False,
    )


@contextmanager
def use_small_gpt_oss() -> Iterator[None]:
    with patch(
        "loom.models.gpt_oss.model.gpt_oss_config", lambda name: small_gpt_oss_config()
    ):
        yield


def build_test_gpt_oss(**kwargs: Any) -> GptOssLM:
    from loom.models import build_model

    with use_small_gpt_oss():
        return build_model("gpt-oss-20b", **kwargs)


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
        # Transformers probes CUDA on import. Hide devices before the server
        # preloads it so its children never inherit an initialized CUDA runtime.
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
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
