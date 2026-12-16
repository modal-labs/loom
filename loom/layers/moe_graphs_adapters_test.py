"""Routed expert replay across changes to live LoRA slots and ranks."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import check_moe_replay, small_gpt_oss_config
from loom.adapters import set_adapter_layout
from loom.engine import PackedDocuments


def _worker(rank: int, store: str, backend: str) -> None:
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
    # Hopper decodes these same packed checkpoints to transient BF16 operands.
    for block in model.decoder_layers():
        block.mlp.experts = make_packed(cfg).to(device)
    model.attach_adapters((LoRAConfig(16),) * 3)
    model.max_lora_rank = 16
    set_adapter_layout(model, (None,) * 3)
    config = TrainingConfig(
        parallelism=Parallelism(
            num_gpus=2,
            cp=2,
            ep=1 if backend == "local" else 2,
            fsdp=2 if backend == "local" else 1,
        ),
        ep_backend="peer" if backend == "peer" else "torch",
        expert_compute=DType.MXFP4,
        microbatch_tokens=1024,
    )
    with Trainer(model, config) as trainer:
        trainer.add_adapter(LoRAConfig(8), slot=0, seed=13)
        trainer.add_adapter(LoRAConfig(12), slot=1, seed=17)
        trainer.add_adapter(LoRAConfig(4, train_mlp=False), slot=2, seed=19)

        def check(*slots: int) -> None:
            def pack(lengths: tuple[int, ...]) -> Microbatch:
                return Microbatch(
                    torch.randint(cfg.vocab_size, (1, sum(lengths)), device=device),
                    packed=PackedDocuments.from_lengths(lengths, device),
                    adapter_slots=torch.tensor(slots, device=device),
                )

            # Discover the layout and update the initially zero B factors.
            trainer.forward_backward(pack((128,) * len(slots)))
            trainer.optim_step()
            # Change the slot boundaries. Bucketed replay also handles a new total.
            lengths = (76, 212, 116)[: len(slots)]
            if backend != "peer":
                lengths = (*lengths[:-1], 128 * len(slots) - sum(lengths[:-1]))
            batch = pack(lengths)

            check_moe_replay(
                trainer,
                lambda: trainer.forward_backward(batch)["loss_sum"],
                allow_unused=True,
            )
            trainer.zero_grad()

        if backend == "peer":
            # A second forward can grow the peer mappings while backward
            # still needs pointers from the first, captured forward.
            check(0)
            batch = Microbatch(torch.randint(cfg.vocab_size, (1, 256), device=device))

            def loss(first: torch.Tensor, inputs: dict) -> torch.Tensor:
                ids = inputs["input_ids"]
                slots = torch.zeros_like(ids)
                slots[:, ids.size(1) // 2 :] = 1
                second = model(
                    ids,
                    adapter_slots=slots,
                    context_parallel=inputs["context_parallel"],
                )
                return first.float().sum() + second.float().square().sum()

            count = check_moe_replay(
                trainer,
                lambda: trainer.forward_backward(batch, loss)["loss"],
                allow_unused=True,
                replay_first=True,
            )
            assert count == 2 * cfg.num_hidden_layers
            trainer.zero_grad()

        check(0, 1)
        check(1, 2)
        check(0, 1, 2)
        check(2)
        trainer.remove_adapter(slot=0)
        trainer.add_adapter(LoRAConfig(4), slot=0, seed=23)
        check(0, 1)
        check(0)
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
@pytest.mark.parametrize("backend", ("peer", "local", "torch"))
def test_moe_replay_with_dynamic_adapters(peer_store: str, backend: str) -> None:
    if torch.cuda.get_device_capability()[0] == 10:
        pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store, backend), nprocs=2)
