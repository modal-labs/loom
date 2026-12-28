"""Compare training with actual MoE graph submissions against eager execution."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from loom import (
    DType,
    LoRAConfig,
    LossChunk,
    LossReduction,
    Microbatch,
    Parallelism,
    Trainer,
    TrainingConfig,
)
from loom._testing import check_moe_replay, small_gpt_oss_config
from loom.adapters import set_adapter_layout
from loom.block_scaled_tensor import BlockScaledTensor
from loom.engine import PackedDocuments, _moe_replay, prepare_microbatch
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState
from loom_miles.forward import miles_logits, miles_microbatch


def test_graph_matches_rounding_sites() -> None:
    from loom.kernels.rounding import RoundingKey
    from loom.layers import MoEGradKeys
    from loom.layers.moe_graph_weights import ExpertWeights

    w = torch.empty(1)
    key = RoundingKey(17)

    def weights(site: RoundingKey | None) -> ExpertWeights:
        return ExpertWeights(w, w, None, None, grad_keys=MoEGradKeys(gate_up=site))

    assert ExpertWeights(w, w, None, None).matches(weights(None))
    captured = weights(key.site("gate"))
    assert captured.matches(weights(key.site("gate")))
    assert not captured.matches(weights(key.site("down")))
    assert not captured.matches(weights(RoundingKey(17).site("gate")))
    assert not captured.matches(weights(None), staged=True)


@pytest.mark.gpu(sm_min=90)
def test_graph_replay_across_direct_and_trainer_calls() -> None:
    pytest.importorskip("quack")
    from loom.models.gpt_oss.model import GptOss

    device = torch.device("cuda", torch.cuda.current_device())
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(cfg, device=device, dtype=torch.bfloat16)
    model.attach_adapters((LoRAConfig(8),))
    ids = torch.randint(cfg.vocab_size, (1, 256), device=device)
    batch = Microbatch(
        ids, packed=PackedDocuments.from_lengths((96, 160), device), sr_seed=42
    )
    config = TrainingConfig(
        microbatch_tokens=256,
        activation_checkpointing=ActivationCheckpointing.PREACT_BF16,
    )
    parameter = next(p for p in model.parameters() if p.requires_grad)
    parameter.grad = saved = torch.ones_like(parameter)
    with Trainer(model, config) as trainer:
        assert parameter.grad is saved and (saved == 1).all()
        trainer.zero_grad()

        def tokens() -> torch.Tensor:
            with _moe_replay(model, batch.sr_seed):
                loss = model(ids).float().square().mean()
                loss.backward()
            return loss.detach()

        def documents() -> torch.Tensor:
            return trainer.forward_backward(batch).loss

        # The token count and adapter slot stay the same across transitions.
        for backward in (tokens, documents, tokens):
            backward()
            trainer.zero_grad()
            # Saving preactivations must not replay any expert forwards.
            assert check_moe_replay(trainer, backward) == 2 * cfg.num_hidden_layers
            trainer.zero_grad()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "case",
    ["full", "lora", pytest.param("mxfp8", marks=pytest.mark.gpu(sm=(100, 103)))],
)
def test_local_graph_buckets(case: str) -> None:
    pytest.importorskip("quack")
    from torch.cuda.graphs import (
        register_graph_capture_start_hook,
        register_graph_replay_start_hook,
    )

    from loom.models.gpt_oss.model import GptOss

    torch.manual_seed(123)
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(cfg, device=device, dtype=torch.bfloat16)
    if case == "lora":
        model.attach_adapters((LoRAConfig(12),))

    def batch(n: int) -> Microbatch:
        return Microbatch(
            torch.randint(cfg.vocab_size, (1, n), device=device), sr_seed=n
        )

    config = TrainingConfig(
        microbatch_tokens=1040,
        moe_cuda_graph_max_tokens=1032,
        training_precision=DType.MXFP8 if case == "mxfp8" else DType.BF16,
    )
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    weights = [p.detach().clone() for p in model.parameters()]
    with Trainer(model, config) as trainer:
        graphs = model._moe_graphs
        assert graphs is not None
        assert sorted(graphs.buckets) == [1024, 1032]
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(gpu_rng, torch.cuda.get_rng_state(device))
        assert not trainer.optimizer.state and not trainer._counts.any()
        for p, original in zip(model.parameters(), weights, strict=True):
            assert p.grad is None
            if isinstance(p, BlockScaledTensor):
                packed = BlockScaledTensor.quantize(
                    original, DType.MXFP8, block_shape=(32, 32)
                )
                assert torch.equal(
                    p.blocks.view(torch.uint8), packed.blocks.view(torch.uint8)
                )
                assert torch.equal(p.scales, packed.scales)
            else:
                assert torch.equal(p, original)

        # Change live lengths in both buckets, including after a larger replay.
        with register_graph_capture_start_hook(lambda _: pytest.fail("recaptured MoE")):
            with register_graph_replay_start_hook(
                lambda _: pytest.fail("above-limit replay")
            ):
                trainer.forward(batch(1040))
                trainer.forward_backward(batch(1040))
            trainer.zero_grad()

            # Scoring replays just the captured forwards, without copying
            # activations out of the shared graph pool for a later backward.
            inputs = batch(512)
            submitted = []
            with (
                register_graph_replay_start_hook(submitted.append),
                patch("torch._foreach_copy_", wraps=torch._foreach_copy_) as copy_tape,
                patch("loom.engine.bind_rounding_seed") as reseed,
            ):
                scores = trainer.forward(inputs).logprobs
            assert submitted == [pair.forward for pair in graphs.buckets[1024]]
            copy_tape.assert_not_called()
            reseed.assert_not_called()
            assert not trainer._counts.any()
            with patch.object(model, "_moe_graphs", None):
                assert torch.equal(scores, trainer.forward(inputs).logprobs)
            trained = trainer.forward_backward(inputs)
            assert torch.equal(scores, trained.logprobs)
            trainer.optim_step()
            for n, size in ((1024, 1024), (1025, 1032), (1032, 1032), (251, 1024)):
                inputs = batch(n)
                submitted = []
                with register_graph_replay_start_hook(submitted.append):
                    replays = check_moe_replay(
                        trainer, lambda: trainer.forward_backward(inputs).logprobs
                    )
                assert replays == 2 * cfg.num_hidden_layers
                assert submitted[0] is graphs.buckets[size][0].forward
                trainer.zero_grad()


def _multi_lora(
    trainer: Trainer, device: torch.device, vocab: int, peer: bool, layers: int
) -> None:
    from torch.cuda.graphs import register_graph_capture_start_hook

    trainer.add_adapter(LoRAConfig(8), slot=0, seed=13)
    trainer.add_adapter(LoRAConfig(12), slot=1, seed=17)
    trainer.add_adapter(LoRAConfig(4, train_mlp=False), slot=2, seed=19)

    # Graphs captured with vacant slots also handle newly installed adapters.
    initial = Microbatch(torch.randint(vocab, (1, 384), device=device), sr_seed=42)
    trainer.forward_backward(initial)
    trainer.optim_step()

    def check(*slots: int) -> None:
        lengths = (76, 212, 116)[: len(slots)]
        mb = Microbatch(
            torch.randint(vocab, (1, sum(lengths)), device=device),
            packed=PackedDocuments.from_lengths(lengths, device),
            adapter_slots=torch.tensor(slots, device=device),
            sr_seed=43,
        )
        replays = check_moe_replay(
            trainer, lambda: trainer.forward_backward(mb).loss, allow_unused=True
        )
        assert replays == 2 * layers
        for i, params in enumerate(trainer._params):
            if i not in slots:
                assert all(p.grad is None for p in params)
        trainer.optim_step()

    if peer:
        # Exercise a second forward before the graph backward.
        inputs = prepare_microbatch(initial, trainer.context_group)

        def loss(chunk: LossChunk) -> torch.Tensor:
            ids = inputs["input_ids"]
            slots = torch.zeros_like(ids)
            slots[:, ids.size(1) // 2 :] = 1
            second = trainer.model(ids, adapter_slots=slots, layout=inputs["layout"])
            return chunk.logprobs.sum() + second.float().square().sum()

        def backward() -> torch.Tensor:
            return trainer.forward_backward(initial, chunk_loss_fn=loss).loss

        check_moe_replay(trainer, backward, allow_unused=True, replay_first=True)
        trainer.zero_grad()

    # A new adapter mix or rank must reuse the graphs warmed by slot zero.
    with register_graph_capture_start_hook(lambda _: pytest.fail("recaptured MoE")):
        for mix in [(0,), (0, 0, 1), (0, 1), (1, 2), (0, 1, 2), (2,)]:
            check(*mix)
        trainer.remove_adapter(slot=0)
        trainer.add_adapter(LoRAConfig(36 if peer else 4), slot=0, seed=23)
        check(0, 1)
        check(0)


def _miles(trainer: Trainer, device: torch.device, vocab: int, rank: int) -> None:
    def backward(batch: Microbatch) -> torch.Tensor:
        with miles_logits(trainer, batch) as logits:
            loss = torch.nn.functional.cross_entropy(
                logits[0, :-1], batch.input_ids[0, 1:]
            )
            loss.backward()
            return loss.detach()

    # Swap the shorter sender, then reuse that layout with fresh tokens.
    for i, lengths in enumerate(((248, 450), (248, 450), (450, 248), (450, 248))):
        n = lengths[rank]
        tokens = torch.randint(vocab, (1, n), device=device)
        inputs = {"tokens": tokens, "total_lengths": [n], "max_seq_lens": [n]}
        batch = miles_microbatch(trainer.model, inputs, sr_seed=i)
        if i:
            check_moe_replay(trainer, lambda: backward(batch))
        else:
            backward(batch)
        trainer.optim_step()


def _worker(rank: int, store: str, case: str, config: TrainingConfig) -> None:
    from loom.models.gpt_oss.model import GptOss
    from loom.models.gpt_oss.packed_test import make_packed

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    layout = config.parallelism
    url = f"file://{store}"
    dist.init_process_group(
        "nccl", init_method=url, rank=rank, world_size=layout.num_gpus, device_id=device
    )
    torch.manual_seed(123)
    cfg = small_gpt_oss_config()
    cfg.hidden_size = cfg.intermediate_size = 256
    cfg.head_dim = 64
    model = GptOss(cfg, device=device, dtype=torch.bfloat16)
    if case not in ("full", "mxfp8"):
        for block in model.decoder_layers():
            block.mlp.experts = make_packed(cfg).to(device)
        if case == "multi":
            capacity = 64 if layout.ep > 1 else 16
            model.attach_adapters((LoRAConfig(capacity),) * 3)
            model.max_lora_rank = capacity
            set_adapter_layout(model, (None,) * 3)
        else:
            model.attach_adapters((LoRAConfig(12),))

    def batch(n: int) -> Microbatch:
        return Microbatch(
            torch.randint(cfg.vocab_size, (1, n), device=device), sr_seed=n
        )

    with (
        # For 260 tokens eager pulls dY per route, while padding to the
        # 1024-token graph bucket enables deduplication.
        patch("loom.kernels.moe.peer.nvlink._MIN_STAGE_BYTES", 512 << 10)
        if case == "buckets"
        else nullcontext(),
        Trainer(
            model,
            config,
            loss_reduction=LossReduction.RANK_MEAN
            if case == "miles"
            else LossReduction.MEAN,
        ) as trainer,
    ):
        torch.manual_seed(271 + rank // layout.cp)
        if case == "multi":
            assert model._moe_graphs is not None and model._moe_graphs.buckets
            assert model.lora_adapters == (None,) * 3
            _multi_lora(
                trainer, device, cfg.vocab_size, layout.ep > 1, cfg.num_hidden_layers
            )
        elif case == "miles":
            _miles(trainer, device, cfg.vocab_size, rank)
        elif case == "buckets":
            graphs = model._moe_graphs
            assert graphs is not None
            trainer.forward_backward(batch(2080))
            trainer.zero_grad()
            assert sorted(graphs.buckets) == [1024, 1032]
            state = TrainingState(model, trainer.optimizer)
            saved = state.state_dict()
            trainer.forward_backward(batch(2048))
            trainer.zero_grad()
            old = graphs.buckets[1024][0].forward
            state.load_state_dict(saved)
            assert graphs.buckets[1024][0].forward is not old
            del old  # Release the captured NCCL communicator before teardown.
            trainer.forward_backward(batch(2048))
            trainer.optim_step()
            model.reserve_peer_workspace(1100)
            trainer.forward_backward(batch(2048))
            trainer.zero_grad()
            batches = [batch(n) for n in (260, 2064, 2080)]

            def accumulate() -> torch.Tensor:
                losses = [trainer.forward_backward(b).loss for b in batches]
                return torch.stack(losses)

            # Two graph buckets and one eager microbatch.
            assert check_moe_replay(trainer, accumulate) == 4 * cfg.num_hidden_layers
        else:
            # Transition from uneven EP lengths to equal lengths in the same bucket.
            n = 252 if layout.ep > layout.cp and rank else 512
            inputs = batch(n)
            scores = trainer.forward(inputs).logprobs
            assert torch.equal(scores, trainer.forward_backward(inputs).logprobs)
            trainer.optim_step()
            sizes = (496, 900) if case == "efsdp" else (n, 384)
            for size in sizes:
                inputs = batch(size)
                check_moe_replay(trainer, lambda: trainer.forward_backward(inputs).loss)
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
    ("case", "layout"),
    [
        ("full", _FSDP),
        ("full", _EP),
        pytest.param("mxfp8", _EP, marks=_BLACKWELL),
        ("multi", _FSDP),
        ("multi", _CP_EP),
        pytest.param("buckets", _CP_EP, marks=_BLACKWELL),
        pytest.param("miles", _MILES, marks=_BLACKWELL),
        pytest.param("efsdp", _EFSDP, marks=[_BLACKWELL, pytest.mark.gpu(count=4)]),
        pytest.param("full", _EFSDP, id="efsdp-bf16", marks=pytest.mark.gpu(count=4)),
        pytest.param(
            "mxfp8",
            _EFSDP,
            id="efsdp-mxfp8",
            marks=[_BLACKWELL, pytest.mark.gpu(count=4)],
        ),
    ],
)
def test_moe_replay(peer_store: str, case: str, layout: Parallelism) -> None:
    pytest.importorskip("quack")
    config = TrainingConfig(
        parallelism=layout,
        training_precision=DType.MXFP8 if case == "mxfp8" else DType.BF16,
        # The nested forward needs one call per microbatch.
        head_chunk_size=0 if case == "multi" and layout.ep > 1 else None,
        microbatch_tokens=2080 if case == "buckets" else 1024,
        moe_cuda_graph_max_tokens=1032 if case == "buckets" else 16384,
        activation_checkpointing=ActivationCheckpointing.LAYER
        if case == "miles"
        else ActivationCheckpointing.PREACT_MXFP8,
    )
    torch.multiprocessing.spawn(
        _worker, args=(peer_store, case, config), nprocs=layout.num_gpus
    )
