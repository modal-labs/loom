"""Model and process helpers for colocated tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    import torch
    from torch import nn
    from transformers import GptOssConfig

    from loom.models.gpt_oss import GptOss


@contextmanager
def reserve_gpus(
    directory: Path, devices: list[int], count: int, *, dedicated: bool = False
) -> Generator[list[int]]:
    """Reserve one compatible GPU or the first `count` local ranks until teardown."""
    import fcntl

    mode = fcntl.LOCK_EX if dedicated else fcntl.LOCK_SH
    with ExitStack() as stack:
        locks = {
            i: stack.enter_context((directory / f"gpu-{i}.lock").open("a"))
            for i in devices
        }
        if count == 1:
            # Spread workers over the devices and try alternatives before waiting.
            start = os.getpid() % len(devices)
            devices = devices[start:] + devices[:start]
            for i in devices:
                try:
                    fcntl.flock(locks[i], mode | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield [i]
                return
        # Distributed tests map rank i to cuda:i. Always lock in rank order.
        for i in devices[:count]:
            fcntl.flock(locks[i], mode)
        yield devices[:count]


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
def use_small_gpt_oss() -> Generator[None]:
    from loom.kernels.attention._testing import reference_attention
    from loom.models.gpt_oss import GptOss
    from loom.models.transformers import random_hf_model

    def build(
        name: str, device: torch.device, dtype: torch.dtype, weights: str, **kwargs: Any
    ) -> GptOss:
        assert name == "gpt-oss-20b" and weights == "random"
        return GptOss(random_hf_model(small_gpt_oss_config(), device, dtype))

    with patch("loom.models.gpt_oss.build_gpt_oss", build), reference_attention():
        yield


def build_test_gpt_oss(*, eager: bool = True, **kwargs: Any) -> GptOss:
    """Use HF eager attention unless the test exercises Loom attention."""
    import torch

    from loom.models import build_model
    from loom.models.gpt_oss import GptOss

    kwargs.setdefault("device", "cpu")
    kwargs.setdefault("dtype", torch.float32)
    with use_small_gpt_oss():
        model = build_model("gpt-oss-20b", **kwargs)
    assert isinstance(model, GptOss)
    if eager:
        model.backbone.set_attn_implementation("eager")
    return model


def build_miles_test_model(
    args: Any,
    device: torch.device,
    *,
    reference: bool = False,
) -> GptOss:
    """CPU reference for Miles checkpoint, parallelism and gradient tests."""
    from loom.models.gpt_oss import GptOss, configure_gpt_oss_training
    from loom.train import ActivationCheckpointing
    from loom_miles.model import _load_policy

    assert device.type == "cpu"
    model = _load_policy(args, device, reference=reference)
    assert isinstance(model, GptOss)
    configure_gpt_oss_training(
        model,
        activation_checkpointing=ActivationCheckpointing.LAYER
        if not reference and args.backend.gradient_checkpointing
        else None,
    )
    if args.backend.context_parallel_size == 1:
        model.backbone.set_attn_implementation("eager")
    return model


def as_replicas[M: nn.Module](model: M) -> M:
    """Reduce this module's gradients with the world's other full replicas."""
    setattr(model, "loom_replicas", True)
    return model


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
