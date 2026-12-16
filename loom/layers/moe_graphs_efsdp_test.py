"""Peer replay after FSDP releases and regathers each packed expert bank."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import check_moe_replay, small_gpt_oss_config


def _worker(rank: int, store: str) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    layout = Parallelism(num_gpus=4, cp=2, ep=2, fsdp=4)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{store}",
        rank=rank,
        world_size=layout.num_gpus,
        device_id=device,
    )
    torch.manual_seed(123)
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(cfg, device=device, dtype=torch.bfloat16).train()
    for block in model.decoder_layers():
        block.mlp.experts = make_packed(cfg).to(device)
    model.attach_adapters((LoRAConfig(16),))
    config = TrainingConfig(
        parallelism=layout,
        ep_backend="peer",
        expert_compute=DType.MXFP4,
        microbatch_tokens=1024,
    )
    # CP peers share a pack, but each E-FSDP peer has independent documents.
    gen = torch.Generator(device=device).manual_seed(271 + rank // layout.cp)

    def batch(n: int) -> Microbatch:
        return Microbatch(
            torch.randint(cfg.vocab_size, (1, n), device=device, generator=gen)
        )

    with Trainer(model, config) as trainer:
        for bank in model.expert_banks():
            assert isinstance(bank.gate_up_proj, DTensor)
            assert isinstance(bank.expert_lora.gate_B, DTensor)
        rng = model.rounding_rng
        assert rng is not None
        trainer.forward_backward(batch(512))
        trainer.optim_step()

        for n in (496, 900):
            inputs = batch(n)
            offset = rng.state_dict()["block_offset"]
            count = check_moe_replay(
                trainer, lambda: trainer.forward_backward(inputs)["loss_sum"]
            )
            assert count == 2 * cfg.num_hidden_layers
            assert rng.state_dict()["block_offset"] > offset
            trainer.optim_step()
    dist.destroy_process_group()


@pytest.mark.gpu(count=4, dedicated=True, sm=(100, 103))
def test_packed_expert_replay_with_efsdp(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=4)
