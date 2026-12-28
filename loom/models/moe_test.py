from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch

from loom._testing import small_gpt_oss_config, small_mistral5_config
from loom.layers.moe import MoEWorkspace
from loom.numerics import DType
from loom.parallelism import ExpertParallel, Parallelism
from loom.train import ActivationCheckpointing, TrainingConfig

from .gpt_oss.experts import MLP
from .mistral5.model import Mistral5
from .moe import ExpertBank


@pytest.mark.parametrize("bias", [False, True])
def test_expert_bank_respects_autocast(bias: bool) -> None:
    bank = ExpertBank(8, 4, 2, bias=bias, zero=True)
    x = torch.ones(2, 8)
    ids = torch.tensor([[0], [1]])
    scores = torch.ones(2, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert bank(x, ids, scores).dtype == torch.bfloat16
    assert bank(x, ids, scores).dtype == torch.float32


def test_gpt_oss_disables_autocast_for_experts() -> None:
    config = small_gpt_oss_config()
    mlp = MLP(config, torch.float32)
    x = torch.ones(2, config.hidden_size)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert mlp(x).dtype == torch.float32


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("fmt", [DType.MXFP4, DType.NVFP4])
def test_peer_replay_follows_fp4_training_policy(bias: bool, fmt: DType) -> None:
    pytest.importorskip("triton")
    model = Mistral5(small_mistral5_config("*E"))
    bank = ExpertBank(64, 64, 4, bias=bias, weight_format=fmt, device="meta")
    model.set_submodule("layers.0.mlp.experts", bank)
    model.expert_parallel = ExpertParallel(torch.distributed.ProcessGroup(0, 2), None)
    peer = MoEWorkspace(
        tokens_per_rank=16,
        topk=2,
        hidden=64,
        experts_per_rank=2,
        lora_rank=8,
    )

    def check_replay(workspace: MoEWorkspace, expected: bool) -> None:
        native = Mock(replay_down=True)
        with patch.object(MoEWorkspace, "_prepare", return_value=(native, None)):
            model._prepare_experts(workspace)
        assert native.replay_down is expected
        assert bank.moe_plan is not None
        assert bank.moe_plan.save_preactivation == (None if expected else DType.BF16)

    model.checkpointing = ActivationCheckpointing.LAYER
    check_replay(peer, True)
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, ep=2),
        activation_checkpointing=model.checkpointing,
    )
    model.configure_training(config)
    check_replay(peer, fmt != DType.MXFP4)
    check_replay(replace(peer, lora_rank=0), True)
    model.configure_training(replace(config, activation_checkpointing=None))
    check_replay(peer, True)
