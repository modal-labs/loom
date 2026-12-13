from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from loom._testing import run_cpu_workers, small_gpt_oss_config
from loom.models.transformers import random_causal_lm
from loom_miles import patch_miles
from loom_miles.model import build_model
from loom_miles.runner import PolicyRunner


def _sft_step(rank: int, root: Path) -> None:
    from miles.backends.fsdp_utils.parallel import create_fsdp_parallel_state
    from miles.backends.training_utils.parallel import set_parallel_state
    from miles.backends.training_utils.torch_native.actor import _step_loss
    from miles.ray.specs.train import TrainerSpec
    from miles.utils.args.runtime import TrainerConfig
    from miles.utils.arguments import parse_args
    from miles.utils.distributed_utils import init_gloo_group

    device = torch.device("cpu")
    torch.manual_seed(27)
    base = random_causal_lm(small_gpt_oss_config(), device, torch.bfloat16)
    base.save_pretrained(root)
    patch_miles()
    sys.argv = [
        "train.py",
        "--train-backend=loom",
        f"--hf-checkpoint={root}",
        "--rollout-batch-size=1",
        "--global-batch-size=1",
        "--num-rollout=1",
        "--actor-num-gpus-per-node=1",
        "--rollout-num-gpus=1",
        "--loss-type=sft_loss",
        "--lora-rank=4",
        "--target-modules=q_proj,v_proj",
    ]
    (trainer,) = TrainerSpec.slice_configs(parse_args())
    config = TrainerConfig.model_validate_json(trainer.model_dump_json())
    assert (
        TrainerSpec.create(config).worker_class == "loom_miles.actor.LoomTrainRayActor"
    )

    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=1
    )
    try:
        init_gloo_group()
        set_parallel_state(create_fsdp_parallel_state(config))
        model = build_model(config, device)
        runner = PolicyRunner(model, config, device)
        ids = torch.tensor([1, 2, 3, 4])
        batch = dict(
            tokens=ids[None],
            unconcat_tokens=[ids],
            total_lengths=[4],
            response_lengths=[2],
            loss_masks=[torch.tensor([1, 0])],
            cu_seqlens_host=(0, 4),
        )
        runner.zero_grad()
        (log,) = runner.forward_backward_step(
            [batch], partial(_step_loss, config, 1, torch.tensor(1))
        )
        expected = -base(ids[None]).logits[0, 1].float().log_softmax(-1)[ids[2]]
        torch.testing.assert_close(log["values"][1], expected)
        assert runner.apply_step().grad_norm > 0
        assert model.backbone.layers[0].self_attn.v_proj.lora_B.weight.count_nonzero()
    finally:
        dist.destroy_process_group()


def test_miles_loom_sft_update(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    # Keep Miles' driver registration and parallel state out of other tests.
    run_cpu_workers(_sft_step, tmp_path, nprocs=1)
