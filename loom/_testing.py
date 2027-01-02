"""Model and process helpers for colocated tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    import torch
    from torch import nn
    from transformers import (
        GptOssConfig,
        MuseGlimmerTextConfig,
        PretrainedConfig,
        PreTrainedModel,
    )

    from loom import Microbatch, Trainer
    from loom._sft import StepResult
    from loom.models.base import BuildOptions
    from loom.models.gpt_oss.model import GptOss
    from loom.models.mistral5.checkpoint import Mistral5Config
    from loom.models.qwen3.model import Qwen3
    from loom.optimizer import Optimizer


def train_step(
    model: nn.Module,
    optimizer: Optimizer,
    microbatches: Sequence[Microbatch],
    *,
    head_chunk_size: int | None = None,
    context_group: torch.distributed.ProcessGroup | None = None,
) -> StepResult:
    """Keep the gradients used by the optimizer for comparison with reference models."""
    from loom._sft import sft_step
    from loom.train import LossReduction, Trainer

    trainer = Trainer._from_prepared(
        model,
        optimizer,
        context_group=context_group,
        head_chunk_size=head_chunk_size,
        loss_reduction=LossReduction.MEAN,
    )
    trainer.zero_grad()
    grads = {}

    def capture(opt: Optimizer, *args: Any) -> None:
        for group in opt.param_groups:
            grads.update((p, p.grad) for p in group["params"] if p.grad is not None)

    with optimizer.register_step_pre_hook(capture):
        result = sft_step(trainer, microbatches)
    for p, grad in grads.items():
        p.grad = grad
    return result


@contextmanager
def reserve_gpus(
    directory: Path, devices: list[int], count: int, *, dedicated: bool = False
) -> Generator[list[int]]:
    """Reserve any compatible set, releasing partial reservations before waiting."""
    import fcntl

    if not 1 <= count <= len(devices):
        raise ValueError("GPU count must fit the available devices")
    mode = fcntl.LOCK_EX if dedicated else fcntl.LOCK_SH
    if count == 1:
        # Spread shared workers over the host instead of always picking GPU 0.
        start = os.getpid() % len(devices)
        devices = devices[start:] + devices[:start]
    with ExitStack() as stack:
        locks = {
            i: stack.enter_context((directory / f"gpu-{i}.lock").open("a"))
            for i in devices
        }
        while True:
            assigned = []
            for i, lock in locks.items():
                try:
                    fcntl.flock(lock, mode | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                assigned.append(i)
                if len(assigned) == count:
                    yield assigned
                    return
            for i in assigned:
                fcntl.flock(locks[i], fcntl.LOCK_UN)
            sleep(0.05)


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


def small_mistral5_config(hybrid_layer_pattern: str = "M-*E") -> Mistral5Config:
    from loom.models.mistral5.checkpoint import Mistral5Config

    return Mistral5Config(
        hidden_size=512,
        intermediate_size=512,
        vocab_size=1024,
        hybrid_layer_pattern=hybrid_layer_pattern,
        gdp_heads=4,
        num_experts=8,
        num_experts_per_token=2,
        expert_latent_dim=256,
        expert_hidden_dim=512,
    )


def small_muse_glimmer_config() -> MuseGlimmerTextConfig:
    """A sliding RoPE layer and a full NoPE layer with a narrower query projection."""
    from transformers import MuseGlimmerTextConfig

    return MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=96,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=3,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_cache=False,
    )


@contextmanager
def use_small_gpt_oss() -> Generator[None]:
    from loom.kernels.attention._testing import reference_attention
    from loom.models.gpt_oss.checkpoint import GptOssPreset
    from loom.models.gpt_oss.model import GptOss

    def build(preset: GptOssPreset, options: BuildOptions) -> GptOss:
        assert preset.checkpoint == "openai/gpt-oss-20b" and options.weights == "random"
        return GptOss(
            small_gpt_oss_config(), device=options.device, dtype=options.dtype
        )

    with patch.object(GptOssPreset, "build", build), reference_attention():
        yield


@contextmanager
def reference_ep() -> Generator[None]:
    """Keep real GPT-OSS expert shards on Gloo, replacing only the GPU transport."""
    from dataclasses import replace

    from loom.kernels.moe._testing import reference_moe
    from loom.layers.moe import MoEPlan, build_moe_plan, run_moe
    from loom.models.gpt_oss.model import GptOss

    def reserve(model: GptOss, tokens_per_rank: int) -> None:
        assert model.expert_parallel is not None and tokens_per_rank > 0
        assert next(model.parameters()).device.type == "cpu"
        banks = model.expert_banks()
        plan = build_moe_plan(
            banks[0].down_proj.device,
            activation=banks[0].activation,
            save_preactivation=None,
        )
        plan.group = model.expert_parallel.group
        for bank in banks:
            bank.moe_plan = plan
        model.peer_tokens_per_rank = tokens_per_rank

    def run(plan: MoEPlan, *args: Any, **kwargs: Any) -> torch.Tensor:
        if plan.group is None:
            return run_moe(plan, *args, **kwargs)
        return reference_moe(
            replace(plan, group=None), *args, group=plan.group, **kwargs
        )

    with (
        patch("loom.hardware.require_peer_access"),
        patch.object(GptOss, "reserve_peer_workspace", reserve),
        patch("loom.models.moe.run_moe", run),
    ):
        yield


def build_test_gpt_oss(**kwargs: Any) -> GptOss:
    import torch

    from loom.models import build_model
    from loom.models.gpt_oss.model import GptOss

    device = torch.device(kwargs.setdefault("device", "cpu"))
    kwargs.setdefault(
        "dtype", torch.bfloat16 if device.type == "cuda" else torch.float32
    )
    with use_small_gpt_oss():
        model = build_model("gpt-oss-20b", **kwargs)
    assert isinstance(model, GptOss)
    return model


def build_miles_test_model(
    args: Any,
    device: torch.device,
    *,
    reference: bool = False,
) -> GptOss:
    """CPU reference for Miles checkpoint, parallelism and gradient tests."""
    from loom.models.gpt_oss.model import GptOss
    from loom.train import ActivationCheckpointing, TrainingConfig
    from loom_miles.model import _load_policy

    assert device.type == "cpu"
    model = _load_policy(args, device, reference=reference)
    assert isinstance(model, GptOss)
    checkpointing = None
    if not reference and args.backend.gradient_checkpointing:
        checkpointing = ActivationCheckpointing.LAYER
    model.configure_training(TrainingConfig(activation_checkpointing=checkpointing))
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
                "loom.models.factory",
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


def random_hf_model(
    config: PretrainedConfig, device: torch.device | str, dtype: torch.dtype
) -> PreTrainedModel:
    """Independent reference for native decoders and checkpoint fixtures."""
    import torch
    from transformers import AutoModelForCausalLM

    with torch.device(device):
        return AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="eager"
        )


def hf_state_dict(native: GptOss | Qwen3) -> dict[str, torch.Tensor]:
    return {k: native.convert_hf_weight(k, v) for k, v in native.state_dict().items()}


def hf_lora_reference(native: GptOss | Qwen3) -> PreTrainedModel:
    """Use the same projection adapters in an independent eager HF decoder."""
    from copy import deepcopy

    from loom.layers.linear import LoRALinear

    embedding = native.model.embed_tokens.weight
    reference = random_hf_model(
        native.model.config, embedding.device, embedding.dtype
    ).requires_grad_(False)
    for name, layer in native.named_modules():
        if isinstance(layer, LoRALinear):
            reference.set_submodule(name, deepcopy(layer))
    reference.load_state_dict(hf_state_dict(native), strict=True)
    return reference


def full_logits(
    trainer: Trainer, batch: Microbatch, *, backward: bool = False
) -> torch.Tensor:
    """Keep all vocabulary columns and the final row for batch invariance tests."""
    from dataclasses import replace

    run = trainer.forward_backward if backward else trainer.forward
    result = run(
        replace(batch, target_ids=batch.input_ids),
        chunk_loss_fn=lambda chunk: (chunk.logprobs.sum(), {"logits": chunk.logits}),
    )
    return result.metrics["logits"]


def check_moe_replay(
    trainer: Trainer,
    backward: Callable[[], torch.Tensor],
    *,
    allow_unused: bool = False,
    replay_first: bool = False,
) -> int:
    """Compare a real graph submission against eager, leaving the second step's gradients."""
    import torch
    from torch.cuda.graphs import register_graph_replay_start_hook
    from torch.distributed.tensor import DTensor

    model = trainer.model
    graphs = getattr(model, "_moe_graphs")
    assert graphs is not None
    replays = []

    def step(replay: bool) -> dict[str, torch.Tensor]:
        before = len(replays)
        with (
            register_graph_replay_start_hook(lambda g: replays.append(id(g))),
            patch.object(model, "_moe_graphs", graphs if replay else None),
        ):
            loss = backward()
        assert (len(replays) > before) == replay
        values = {"loss": loss.detach().clone()}
        for name, p in model.named_parameters():
            if p.requires_grad and not allow_unused:
                assert p.grad is not None, name
            if (grad := p.grad) is not None:
                if isinstance(grad, DTensor):
                    grad = grad.to_local()
                values[name] = grad.clone()
        return values

    first = step(replay_first)
    trainer.zero_grad()
    second = step(not replay_first)
    # Unused adapter leaves must keep grad=None.
    assert first.keys() == second.keys()
    for name, value in first.items():
        lhs, rhs = value.flatten(), second[name].flatten()
        assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8)), name
    return len(replays)
