from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from loom._testing import build_miles_test_model as build_model
from loom._testing import run_cpu_workers, small_gpt_oss_config
from loom.kernels.attention._testing import reference_attention
from loom.models.transformers import random_hf_model
from loom_miles import patch_miles
from loom_miles.parallel import initialize_parallelism, parallelism
from loom_miles.runner import PolicyRunner


@reference_attention()
def _sft_step(rank: int, root: Path) -> None:
    from miles.backends.training_utils.data.rollout import DataIterator, get_batch
    from miles.backends.training_utils.torch_native.actor import (
        _count_step_loss_tokens,
        _step_loss,
    )
    from miles.platforms import current_platform
    from miles.ray.specs.train import TrainerSpec
    from miles.utils.args.runtime import TrainerConfig
    from miles.utils.arguments import parse_args
    from miles.utils.distributed_utils import init_gloo_group
    from miles.utils.types import RolloutBatch

    device = torch.device("cpu")
    patch_miles()
    sys.argv = [
        "train.py",
        "--train-backend=loom",
        f"--hf-checkpoint={root}",
        "--rollout-batch-size=2",
        "--global-batch-size=2",
        "--micro-batch-size=2",
        "--num-rollout=1",
        "--actor-num-gpus-per-node=2",
        "--rollout-num-gpus=1",
        "--context-parallel-size=2",
        "--expert-model-parallel-size=2",
        "--loss-type=sft_loss",
        "--calculate-per-token-loss",
        "--clip-grad=0.05",
        "--lora-rank=4",
        "--target-modules=attn,mlp,unembed",
        "--experts-shared-outer-loras",
    ]
    (trainer,) = TrainerSpec.slice_configs(parse_args())
    config = TrainerConfig.model_validate_json(trainer.model_dump_json())
    assert (
        TrainerSpec.create(config).worker_class == "loom_miles.actor.LoomTrainRayActor"
    )
    layout = parallelism(config.backend)
    assert layout.cp == layout.ep == layout.fsdp == 2

    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2
    )
    try:
        init_gloo_group()
        experts = initialize_parallelism(layout)
        # Use FP32 to isolate sharding and loss scaling from BF16 rounding.
        serial = config.model_copy(deep=True)
        with serial.backend.force_all_mutable() as backend:
            backend.world_size = 1
            backend.context_parallel_size = 1
            backend.expert_model_parallel_size = 1
        torch.manual_seed(35)
        ref = build_model(serial, device).float()
        torch.manual_seed(35)
        model = build_model(config, device).float()
        # The expert plan selects its accumulation dtype from the weights.
        assert experts is not None
        model.configure_expert_parallel(experts, backend="torch")
        runner = PolicyRunner(model, config, device)

        # Unequal responses, masked tokens and an independent alignment tail.
        docs = [torch.arange(1, 12), torch.arange(12, 19)]
        masks = [torch.tensor([1, 1, 0, 1, 0, 1, 1, 1]), torch.tensor([0, 1, 1])]
        data: RolloutBatch = dict(
            tokens=docs,
            total_lengths=list(map(len, docs)),
            response_lengths=list(map(len, masks)),
            loss_masks=masks,
        )
        iterator = DataIterator(data, micro_batch_size=config.micro_batch_size)
        with patch.object(current_platform, "current_device", return_value=device):
            (count,) = _count_step_loss_tokens(iterator, [1])
            batch = get_batch(
                iterator.reset(), list(data), pad_multiplier=8, get_position_ids=True
            )
        assert batch["cu_seqlens_host"] == (0, 12, 20, 32)
        runner.zero_grad()
        (log,) = runner.forward_backward_step(
            [batch], partial(_step_loss, config, 1, count)
        )
        metrics = runner.apply_step()

        losses = []
        for ids, mask in zip(docs, masks, strict=True):
            logits = ref(ids[None])[0, -len(mask) - 1 : -1]
            nll = F.cross_entropy(logits, ids[-len(mask) :], reduction="none")
            losses.append(nll[mask.bool()])
        expected = torch.cat(losses).mean()
        expected.backward()
        loss = log["values"][1]
        dist.all_reduce(loss)
        torch.testing.assert_close(loss / count, expected)
        norm = torch.nn.utils.clip_grad_norm_(
            ref.parameters(), config.backend.clip_grad
        )
        assert norm > config.backend.clip_grad
        assert metrics.grad_norm == pytest.approx(norm.item(), rel=2e-5)
        owned = set(model.expert_sharded_parameters())
        head_weight = model.get_parameter("lm_head.lora_B.weight")
        assert owned and isinstance(head_weight, DTensor)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            grad = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            target = ref.get_parameter(name).grad
            assert target is not None, name
            if p in owned:
                target = target.chunk(layout.ep)[rank]
            torch.testing.assert_close(grad, target, rtol=2e-5, atol=1e-7, msg=name)
        assert head_weight.to_local().count_nonzero()
    finally:
        dist.destroy_process_group()


@reference_attention()
def _policy_scoring(rank: int, root: Path) -> None:
    from miles.backends.training_utils.data.rollout import prepare_rollout_data
    from miles.platforms import current_platform
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard
    from miles.ray.specs.train import TrainerSpec
    from miles.utils.args.runtime import TrainerConfig
    from miles.utils.arguments import parse_args
    from miles.utils.distributed_utils import init_gloo_group

    from loom_miles.actor import LoomTrainRayActor

    device = torch.device("cpu")
    patch_miles()

    def trainer_config(*flags: str) -> TrainerConfig:
        sys.argv = [
            "train.py",
            "--train-backend=loom",
            f"--hf-checkpoint={root}",
            "--rollout-batch-size=2",
            "--global-batch-size=2",
            "--micro-batch-size=2",
            "--num-rollout=1",
            "--actor-num-gpus-per-node=2",
            "--rollout-num-gpus=1",
            "--context-parallel-size=2",
            "--expert-model-parallel-size=2",
            "--loss-type=policy_loss",
            "--advantage-estimator=grpo",
            "--lora-rank=4",
            "--target-modules=attn,mlp,unembed",
            "--experts-shared-outer-loras",
            *flags,
        ]
        (trainer,) = TrainerSpec.slice_configs(parse_args())
        return TrainerConfig.model_validate_json(trainer.model_dump_json())

    skipped = trainer_config()
    scored = trainer_config("--no-skip-actor-forward-only")
    assert skipped.skip_actor_forward_only and not scored.skip_actor_forward_only

    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2
    )
    try:
        init_gloo_group()
        experts = initialize_parallelism(parallelism(skipped.backend))
        torch.manual_seed(35)
        model = build_model(skipped, device).float()
        assert experts is not None
        model.configure_expert_parallel(experts, backend="torch")

        def gradients(config: TrainerConfig) -> tuple[dict, int, list, dict]:
            runner = PolicyRunner(model, config, device)
            actor = object.__new__(LoomTrainRayActor)
            actor.args, actor.model, actor.runner = config, model, runner
            actor.model_parts, actor.output_store = [model], None
            actor.prof = Mock(
                iterate_train_log_probs=lambda progress: progress,
                iterate_train_actor=lambda progress: progress,
            )
            docs = [list(range(1, 12)), list(range(12, 19))]
            responses = [8, 3]
            shard = dict(
                tokens=docs,
                total_lengths=list(map(len, docs)),
                response_lengths=responses,
                loss_masks=[[1, 1, 0, 1, 0, 1, 1, 1], [0, 1, 1]],
                rollout_log_probs=[[-1.0] * n for n in responses],
                rewards=[1.0, -0.5],
                raw_reward=[1.0, -0.5],
                truncated=[0, 0],
                sample_indices=[0, 1],
                rollout_ids=[0, 1],
                partition=[0, 1],
            )
            grads: dict[str, torch.Tensor] = {}
            losses: list = []

            def record(step: int, reduced: list) -> None:
                # Miles frees the gradients once its last step finishes.
                losses.extend(reduced)
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        grad = p.grad
                        if isinstance(grad, DTensor):
                            grad = grad.full_tensor()
                        grads[name] = grad.clone()

            with (
                patch.object(current_platform, "current_device", return_value=device),
                patch.object(
                    runner, "forward_only_step", wraps=runner.forward_only_step
                ) as scoring,
            ):
                data = prepare_rollout_data(
                    config, process_rollout_data_shard(config, shard)
                )
                iterator, schedule = actor._score_rollout(runner, data)
                # As Miles' compile warmup does: backward without the optimizer step.
                actor._forward_backward_steps(
                    runner, iterator, schedule, finish_step=record
                )
            return grads, scoring.call_count, losses, data

        without, passes, skipped_losses, data = gradients(skipped)
        assert passes == 0 and "log_probs" not in data
        expected, passes, scored_losses, data = gradients(scored)
        assert passes == 1 and len(data["log_probs"]) == 2
        assert without.keys() == expected.keys() and expected
        assert any(grad.count_nonzero() for grad in expected.values())
        for name, grad in expected.items():
            torch.testing.assert_close(
                without[name], grad, rtol=1e-4, atol=1e-7, msg=name
            )
        for ours, theirs in zip(skipped_losses, scored_losses, strict=True):
            torch.testing.assert_close(
                ours["values"], theirs["values"], rtol=1e-4, atol=1e-6
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_miles_policy_loss_skips_actor_scoring(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    torch.manual_seed(27)
    base = random_hf_model(small_gpt_oss_config(), "cpu", torch.bfloat16)
    base.save_pretrained(tmp_path)
    run_cpu_workers(_policy_scoring, tmp_path)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_miles_cp2_ep2_fsdp2_sft_update(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    torch.manual_seed(27)
    base = random_hf_model(small_gpt_oss_config(), "cpu", torch.bfloat16)
    base.save_pretrained(tmp_path)
    # Keep Miles' driver registration and parallel state out of other tests.
    run_cpu_workers(_sft_step, tmp_path)
