from __future__ import annotations

import math
import sys
from argparse import Namespace
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from loom._testing import build_miles_test_model as build_model
from loom._testing import (
    random_hf_model,
    reference_ep,
    run_cpu_workers,
    small_gpt_oss_config,
)
from loom.kernels.attention._testing import reference_attention
from loom_miles import patch_miles
from loom_miles.parallel import initialize_parallelism, parallelism


@reference_attention()
@reference_ep()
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

    from loom.adapters import parameters_by_slot
    from loom_miles.runner import PolicyRunner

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
        "--multi-lora-n-adapters=2",
        "--target-modules=attn,mlp,unembed",
        "--experts-shared-outer-loras",
    ]
    args = parse_args()
    assert args.custom_generate_function_path is not None
    assert args.custom_convert_samples_to_train_data_path is not None
    assert args.custom_generate_function_path.path == "loom_miles.rollout.generate"
    assert args.custom_convert_samples_to_train_data_path.path == (
        "loom_miles.rollout.convert_samples_to_train_data"
    )
    assert args.sglang.models[0].update_weights
    assert args.sglang.common_value("max_loras_per_batch") == 2
    (trainer,) = TrainerSpec.slice_configs(args)
    config = TrainerConfig.model_validate_json(trainer.model_dump_json())
    assert (
        TrainerSpec.create(config).worker_class == "loom_miles.actor.LoomTrainRayActor"
    )
    layout = parallelism(config.backend)
    assert layout.cp == layout.ep == layout.fsdp == 2
    assert config.train_env_vars["NCCL_CUMEM_ENABLE"] == "1"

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
        model.configure_expert_parallel(experts)
        runner = PolicyRunner(model, config, device)

        # Unequal responses, masked tokens and an independent alignment tail.
        docs = [torch.arange(1, 12), torch.arange(12, 19)]
        masks = [torch.tensor([1, 1, 0, 1, 0, 1, 1, 1]), torch.tensor([0, 1, 1])]
        data: dict = dict(
            tokens=docs,
            total_lengths=list(map(len, docs)),
            response_lengths=list(map(len, masks)),
            loss_masks=masks,
            adapter_slots=[0, 1],
            n_adapters=2,
        )
        iterator = DataIterator(data, micro_batch_size=config.micro_batch_size)

        def pack() -> dict:
            with patch.object(current_platform, "current_device", return_value=device):
                return get_batch(
                    iterator.reset(),
                    ["tokens", "total_lengths", "response_lengths", "loss_masks"],
                    pad_multiplier=8,
                    get_position_ids=True,
                )

        with patch.object(current_platform, "current_device", return_value=device):
            (count,) = _count_step_loss_tokens(iterator, [1])
        batch = pack()
        assert batch["cu_seqlens_host"] == (0, 12, 20, 32)
        assert batch["adapter_token_counts"].tolist() == [6, 10]
        (score,) = runner.forward_only_step(
            iter([batch]), lambda logits, _: {"logits": logits}
        )
        assert not score["logits"].requires_grad
        runner.zero_grad()
        rng = torch.get_rng_state()
        # Repeat the pack so two calls must accumulate before the optimizer step.
        with patch.object(
            runner.trainer, "_execution", wraps=runner.trainer._execution
        ) as backward:
            log, _ = runner.forward_backward_step(
                iter([batch, batch]), partial(_step_loss, config, 2, 2 * count)
            )
        assert len({call.args[0].sr_seed for call in backward.call_args_list}) == 2
        targets = runner.trainer._counts.clone()
        dist.all_reduce(targets)
        assert targets.tolist() == [2 * int(m.sum()) for m in masks]
        gradients: dict[str, torch.Tensor] = {}

        def capture(
            optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
        ) -> None:
            for name, p in model.named_parameters():
                if p.grad is not None:
                    gradients[name] = p.grad.detach().clone()

        epoch = runner.lr_scheduler.last_epoch
        with runner.optimizer.register_step_pre_hook(capture):
            metrics = runner.apply_step()
        assert runner.lr_scheduler.last_epoch == epoch + 1
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(p.grad is None for p in model.parameters())

        losses = []
        for slot, (ids, mask) in enumerate(zip(docs, masks, strict=True)):
            logits = ref(ids[None], adapter_slots=torch.full_like(ids[None], slot))[
                0, -len(mask) - 1 : -1
            ]
            nll = F.cross_entropy(logits, ids[-len(mask) :], reduction="none")
            losses.append(nll[mask.bool()])
        expected = torch.cat(losses).mean()
        expected.backward()
        loss = log["values"][1]
        dist.all_reduce(loss)
        torch.testing.assert_close(loss / count, expected)
        serial_optimizer = torch.optim.AdamW(
            p for p in ref.parameters() if p.requires_grad
        )
        norms = [
            torch.nn.utils.clip_grad_norm_(params, config.backend.clip_grad).item()
            for params in parameters_by_slot(ref, serial_optimizer)
        ]
        assert len(norms) == 2 and min(norms) > config.backend.clip_grad
        assert metrics.grad_norm == pytest.approx(math.hypot(*norms), rel=2e-5)
        owned = set(model.expert_sharded_parameters())
        # FSDP shards the input embedding while the frozen head is replicated.
        assert owned and isinstance(
            model.get_parameter("model.embed_tokens.weight"), DTensor
        )
        assert not isinstance(model.get_parameter("lm_head.weight"), DTensor)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            grad = gradients[name]
            target = ref.get_parameter(name).grad
            assert target is not None, name
            if p in owned:
                target = target.chunk(layout.ep)[rank]
            torch.testing.assert_close(grad, target, rtol=2e-5, atol=1e-7, msg=name)
        assert model.get_parameter("lm_head.lora_B.weight").count_nonzero()

        # A slot 1 update must leave slot 0's weights, moments and step counters intact.
        idle, active = parameters_by_slot(model, runner.optimizer)
        assert all(runner.optimizer.state[p]["step"].item() == 1 for p in idle)

        def snapshot() -> list[torch.Tensor]:
            return [
                t.detach().clone()
                for p in idle
                for t in (p, *runner.optimizer.state[p].values())
            ]

        before = snapshot()
        data["adapter_slots"] = [1, 1]
        runner.forward_backward_step(
            iter([pack()]), partial(_step_loss, config, 1, count)
        )
        runner.apply_step()
        assert all(runner.optimizer.state[p]["step"].item() == 2 for p in active)
        torch.testing.assert_close(snapshot(), before, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@reference_attention()
@reference_ep()
def _policy_scoring(rank: int, root: Path) -> None:
    from miles.backends.training_utils.data.rollout import prepare_rollout_data
    from miles.platforms import current_platform
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard
    from miles.ray.specs.train import TrainerSpec
    from miles.utils.args.runtime import TrainerConfig
    from miles.utils.arguments import parse_args
    from miles.utils.distributed_utils import init_gloo_group

    from loom_miles.actor import LoomTrainRayActor
    from loom_miles.runner import PolicyRunner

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
        model.configure_expert_parallel(experts)

        def gradients(config: TrainerConfig) -> tuple[dict[str, torch.Tensor], int]:
            runner = PolicyRunner(model, config, device)
            actor = object.__new__(LoomTrainRayActor)
            actor.args, actor.model, actor.runner = config, model, runner
            actor.model_parts, actor.output_store = [model], None
            actor.prof = Mock(
                iterate_train_log_probs=lambda progress: progress,
                iterate_train_actor=lambda progress: progress,
            )
            docs = [list(range(1, 12)), list(range(12, 19))]
            shard = dict(
                tokens=docs,
                total_lengths=list(map(len, docs)),
                response_lengths=[8, 3],
                loss_masks=[[1, 1, 0, 1, 0, 1, 1, 1], [0, 1, 1]],
                rollout_log_probs=[[-1.0] * 8, [-1.0] * 3],
                rewards=[1.0, -0.5],
                raw_reward=[1.0, -0.5],
                truncated=[0, 0],
                sample_indices=[0, 1],
                rollout_ids=[0, 1],
                partition=[0, 1],
            )
            grads: dict[str, torch.Tensor] = {}

            def record(step: int, reduced: list) -> None:
                # Miles frees the gradients once its last step finishes.
                for name, p in model.named_parameters():
                    grad = p.grad
                    if grad is not None:
                        full = grad.full_tensor() if isinstance(grad, DTensor) else grad
                        grads[name] = full.clone()

            with (
                patch.object(current_platform, "current_device", return_value=device),
                patch.object(
                    runner, "forward_only_step", wraps=runner.forward_only_step
                ) as scoring,
            ):
                data = prepare_rollout_data(
                    Namespace(**dict(config)), process_rollout_data_shard(config, shard)
                )
                iterator, schedule = actor._score_rollout(runner, data)
                actor._forward_backward_steps(
                    runner, iterator, schedule, finish_step=record
                )
            return grads, scoring.call_count

        without, passes = gradients(skipped)
        assert passes == 0
        expected, passes = gradients(scored)
        assert passes == 1 and expected
        for name, grad in expected.items():
            torch.testing.assert_close(
                without[name], grad, rtol=1e-4, atol=1e-7, msg=name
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
