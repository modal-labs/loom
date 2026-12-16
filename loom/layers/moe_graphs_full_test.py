"""Replay native GPT-OSS experts across full-model AdamW updates."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom import DType, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import check_moe_replay, small_gpt_oss_config


def _check(config: TrainingConfig) -> None:
    from loom.models.gpt_oss.model import GptOss

    torch.manual_seed(123)
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(cfg, device="cuda", dtype=torch.bfloat16).train()

    # Exact EP replay needs the whole shape even when only one rank is shorter.
    n = (
        252
        if config.parallelism.ep > config.parallelism.cp and dist.get_rank()
        else 512
    )

    def batch() -> Microbatch:
        return Microbatch(torch.randint(cfg.vocab_size, (1, n), device="cuda"))

    with Trainer(model, config) as trainer:
        rng = model.rounding_rng
        if config.training_precision == DType.MXFP8:
            assert rng is not None

        # Discover the layer layout, then reuse the bucket with new weights and routes.
        trainer.forward_backward(batch())
        trainer.optim_step()
        for _ in range(2):
            inputs = batch()
            check_moe_replay(
                trainer, lambda: trainer.forward_backward(inputs)["loss_sum"]
            )
            trainer.optim_step()


@pytest.mark.gpu(sm=(90, 100, 103))
def test_full_moe_replay_local() -> None:
    pytest.importorskip("quack")
    _check(TrainingConfig(microbatch_tokens=512))


def _worker(rank: int, store: str, config: TrainingConfig) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
    )
    _check(config)
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
@pytest.mark.parametrize(
    ("backend", "precision"),
    [
        ("peer", DType.BF16),
        ("torch", DType.BF16),
        ("fsdp", DType.BF16),
        pytest.param("peer", DType.MXFP8, marks=pytest.mark.gpu(sm=(100, 103))),
    ],
)
def test_full_moe_replay_distributed(
    peer_store: str, backend: str, precision: DType
) -> None:
    pytest.importorskip("quack")
    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, fsdp=2)
        if backend == "fsdp"
        else Parallelism(num_gpus=2, cp=1, ep=2),
        ep_backend="torch" if backend == "fsdp" else backend,
        training_precision=precision,
        microbatch_tokens=512,
    )
    torch.multiprocessing.spawn(_worker, args=(peer_store, config), nprocs=2)
