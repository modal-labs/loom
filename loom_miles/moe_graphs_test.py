"""Peer MoE replay with the Miles forward and unequal data-parallel inputs."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

from loom import DType, LoRAConfig, Parallelism, Trainer, TrainingConfig
from loom._testing import check_moe_replay, small_gpt_oss_config
from loom.train import ActivationCheckpointing
from loom_miles.forward import miles_forward


def _worker(rank: int, store: str, policy: ActivationCheckpointing) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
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
        parallelism=Parallelism(num_gpus=2, cp=1, ep=2, fsdp=2),
        ep_backend="peer",
        expert_compute=DType.MXFP4,
        microbatch_tokens=1024,
        activation_checkpointing=policy,
    )
    gen = torch.Generator(device=device).manual_seed(731 + rank)

    def batch(n: int) -> dict:
        tokens = torch.randint(cfg.vocab_size, (1, n), device=device, generator=gen)
        return {"tokens": tokens, "total_lengths": [n], "max_seq_lens": [n]}

    def loss(logits: torch.Tensor, inputs: dict) -> torch.Tensor:
        return F.cross_entropy(logits[0, :-1].float(), inputs["tokens"][0, 1:])

    with Trainer(model, config, forward_fn=miles_forward) as trainer:
        rng = model.rounding_rng
        assert rng is not None
        short, long = 248, 450
        # Discover the expert calls and update the initially zero LoRA B factors.
        trainer.forward_backward(batch((short, long)[rank]), loss)
        trainer.optim_step()

        # Swap the shorter sender, then reuse that shape with fresh tokens.
        for lengths in ((short, long), (long, short), (long, short)):
            inputs = batch(lengths[rank])
            offset = rng.state_dict()["block_offset"]
            count = check_moe_replay(
                trainer, lambda: trainer.forward_backward(inputs, loss)["loss"]
            )
            assert count >= 2 * cfg.num_hidden_layers
            assert rng.state_dict()["block_offset"] > offset
            trainer.optim_step()
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize(
    "policy",
    (ActivationCheckpointing.PREACT_MXFP8, ActivationCheckpointing.LAYER_OFFLOAD),
)
def test_miles_forward_graphs_with_unequal_peer_inputs(
    peer_store: str, policy: ActivationCheckpointing
) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store, policy), nprocs=2)
