from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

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


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_miles_cp2_ep2_fsdp2_sft_update(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    torch.manual_seed(27)
    base = random_hf_model(small_gpt_oss_config(), "cpu", torch.bfloat16)
    base.save_pretrained(tmp_path)
    # Keep Miles' driver registration and parallel state out of other tests.
    run_cpu_workers(_sft_step, tmp_path)


def _small_token_budget(rank: int, root: Path) -> None:
    from miles.ray.specs.train import TrainerSpec
    from miles.utils.args.runtime import TrainerConfig
    from miles.utils.arguments import parse_args

    patch_miles()
    sys.argv = [
        "train.py",
        "--train-backend=loom",
        f"--hf-checkpoint={root}",
        "--rollout-batch-size=2",
        "--global-batch-size=2",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu=8192",
        "--num-rollout=1",
        "--actor-num-gpus-per-node=2",
        "--rollout-num-gpus=1",
        "--context-parallel-size=2",
        "--expert-model-parallel-size=2",
        "--loss-type=sft_loss",
        "--lora-rank=4",
        "--target-modules=attn,mlp,unembed",
        "--experts-shared-outer-loras",
    ]
    (trainer,) = TrainerSpec.slice_configs(parse_args())
    config = TrainerConfig.model_validate_json(trainer.model_dump_json())
    with pytest.warns(UserWarning, match="--max-tokens-per-gpu 8192"):
        TrainerSpec.create(config)


def test_miles_small_token_budget_warns(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    random_hf_model(small_gpt_oss_config(), "cpu", torch.bfloat16).save_pretrained(
        tmp_path
    )
    run_cpu_workers(_small_token_budget, tmp_path)
