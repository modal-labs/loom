"""Compare training with actual MoE graph submissions against eager execution."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import check_moe_replay, small_gpt_oss_config
from loom.adapters import set_adapter_layout
from loom.engine import PackedDocuments
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState
from loom_miles.forward import miles_forward


def _multi_lora(trainer: Trainer, device: torch.device, vocab: int, peer: bool) -> None:
    trainer.add_adapter(LoRAConfig(8), slot=0, seed=13)
    trainer.add_adapter(LoRAConfig(12), slot=1, seed=17)
    trainer.add_adapter(LoRAConfig(4, train_mlp=False), slot=2, seed=19)

    def check(*slots: int) -> None:
        def pack(lengths: tuple[int, ...]) -> Microbatch:
            return Microbatch(
                torch.randint(vocab, (1, sum(lengths)), device=device),
                packed=PackedDocuments.from_lengths(lengths, device),
                adapter_slots=torch.tensor(slots, device=device),
            )

        trainer.forward_backward(pack((128,) * len(slots)))
        trainer.optim_step()
        # Move document boundaries. Peer buckets also allow a new total.
        lengths = (76, 212, 116)[: len(slots)]
        if not peer:
            lengths = (*lengths[:-1], 128 * len(slots) - sum(lengths[:-1]))
        batch = pack(lengths)
        check_moe_replay(
            trainer,
            lambda: trainer.forward_backward(batch)["loss_sum"],
            allow_unused=True,
        )
        trainer.zero_grad()

    if peer:
        check(0)
        batch = Microbatch(torch.randint(vocab, (1, 256), device=device))

        def loss(first: torch.Tensor, inputs: dict) -> torch.Tensor:
            # Grow peer mappings while backward still needs the first forward.
            ids = inputs["input_ids"]
            slots = torch.zeros_like(ids)
            slots[:, ids.size(1) // 2 :] = 1
            second = trainer.model(
                ids, adapter_slots=slots, context_parallel=inputs["context_parallel"]
            )
            return first.float().sum() + second.float().square().sum()

        check_moe_replay(
            trainer,
            lambda: trainer.forward_backward(batch, loss)["loss"],
            allow_unused=True,
            replay_first=True,
        )
        trainer.zero_grad()

    check(0, 1)
    check(1, 2)
    check(0, 1, 2)
    check(2)
    trainer.remove_adapter(slot=0)
    trainer.add_adapter(LoRAConfig(4), slot=0, seed=23)
    check(0, 1)
    check(0)


def _miles(trainer: Trainer, device: torch.device, vocab: int, rank: int) -> None:
    def loss(logits: torch.Tensor, inputs: dict) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(
            logits[0, :-1].float(), inputs["tokens"][0, 1:]
        )

    # Swap the shorter sender, then reuse that layout with fresh tokens.
    for i, lengths in enumerate(((248, 450), (248, 450), (450, 248), (450, 248))):
        n = lengths[rank]
        tokens = torch.randint(vocab, (1, n), device=device)
        batch = {"tokens": tokens, "total_lengths": [n], "max_seq_lens": [n]}
        if i:
            check_moe_replay(
                trainer, lambda: trainer.forward_backward(batch, loss)["loss"]
            )
        else:
            trainer.forward_backward(batch, loss)
        trainer.optim_step()


def _worker(rank: int, store: str, case: str, config: TrainingConfig) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    layout = config.parallelism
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
    model = GptOss(cfg, device=device, dtype=torch.bfloat16)
    if config.expert_compute == DType.MXFP4:
        for block in model.decoder_layers():
            block.mlp.experts = make_packed(cfg).to(device)
        if case == "multi":
            model.attach_adapters((LoRAConfig(16),) * 3)
            model.max_lora_rank = 16
            set_adapter_layout(model, (None,) * 3)
        else:
            model.attach_adapters((LoRAConfig(12),))

    def batch(n: int) -> Microbatch:
        return Microbatch(torch.randint(cfg.vocab_size, (1, n), device=device))

    forward = miles_forward if case == "miles" else None
    with Trainer(model, config, forward_fn=forward) as trainer:
        torch.manual_seed(271 + rank // layout.cp)
        if case == "multi":
            _multi_lora(trainer, device, cfg.vocab_size, config.ep_backend == "peer")
        elif case == "miles":
            _miles(trainer, device, cfg.vocab_size, rank)
        elif case == "buckets":
            graphs = model._moe_graphs
            assert graphs is not None
            trainer.forward_backward(batch(2080))
            trainer.zero_grad()
            assert not graphs.buckets
            state = TrainingState(model, trainer.optimizer)
            saved = state.state_dict()
            trainer.forward_backward(batch(2048))
            trainer.zero_grad()
            assert sorted(b.tokens for b in graphs.buckets) == [1024, 1032]
            state.load_state_dict(saved)
            assert not graphs.buckets
            trainer.forward_backward(batch(2048))
            trainer.optim_step()
            model.reserve_peer_workspace(1100)
            trainer.forward_backward(batch(2048))
            trainer.zero_grad()
            batches = [batch(n) for n in (260, 2064, 2080)]

            def accumulate() -> torch.Tensor:
                return torch.stack(
                    [trainer.forward_backward(b)["loss_sum"] for b in batches]
                )

            assert check_moe_replay(trainer, accumulate) == 4 * cfg.num_hidden_layers
        else:
            # Exact EP replay needs the whole shape even if only one rank is shorter.
            n = 252 if layout.ep > layout.cp and rank else 512
            trainer.forward_backward(batch(n))
            trainer.optim_step()
            for size in (496, 900) if case == "efsdp" else (n, n):
                inputs = batch(size)
                check_moe_replay(
                    trainer, lambda: trainer.forward_backward(inputs)["loss_sum"]
                )
                trainer.optim_step()
    assert model._moe_graphs is None
    dist.destroy_process_group()


_CP_EP = Parallelism(num_gpus=2, cp=2, ep=2)
_FSDP = Parallelism(num_gpus=2, cp=2, fsdp=2)
_EP = Parallelism(num_gpus=2, ep=2)
_MILES = Parallelism(num_gpus=2, ep=2, fsdp=2)
_EFSDP = Parallelism(num_gpus=4, cp=2, ep=2, fsdp=4)
_BLACKWELL = pytest.mark.gpu(sm=(100, 103))


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
@pytest.mark.parametrize(
    ("case", "backend", "layout"),
    [
        ("full", "torch", _FSDP),
        ("full", "torch", _EP),
        ("full", "peer", _EP),
        pytest.param("mxfp8", "peer", _EP, marks=_BLACKWELL),
        ("multi", "torch", _FSDP),
        ("multi", "torch", _CP_EP),
        ("multi", "peer", _CP_EP),
        pytest.param("buckets", "peer", _CP_EP, marks=_BLACKWELL),
        pytest.param("miles", "peer", _MILES, marks=_BLACKWELL),
        pytest.param(
            "efsdp", "peer", _EFSDP, marks=[_BLACKWELL, pytest.mark.gpu(count=4)]
        ),
    ],
)
def test_moe_replay(
    peer_store: str, case: str, backend: str, layout: Parallelism
) -> None:
    pytest.importorskip("quack")
    config = TrainingConfig(
        parallelism=layout,
        ep_backend=backend,
        expert_compute=DType.BF16 if case in ("full", "mxfp8") else DType.MXFP4,
        training_precision=DType.MXFP8 if case == "mxfp8" else DType.BF16,
        microbatch_tokens=2080 if case == "buckets" else 1024,
        moe_cuda_graph_max_tokens=1032 if case == "buckets" else 16384,
        activation_checkpointing=ActivationCheckpointing.LAYER_OFFLOAD
        if case == "miles"
        else ActivationCheckpointing.PREACT_MXFP8,
    )
    torch.multiprocessing.spawn(
        _worker, args=(peer_store, case, config), nprocs=layout.num_gpus
    )
