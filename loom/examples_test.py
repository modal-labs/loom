"""End-to-end checks for the runnable examples."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from examples.pretrain import TinyMoE, main, token_batches
from loom import Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers import QuantileRouter
from loom.models._testing import process_group
from loom.optimizer import MuonAdamWConfig
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState


def test_image_patches_group_neighbors_before_merging(tmp_path: Path) -> None:
    import puhu

    from examples.image_sft import _pixels
    from loom.models.qwen3_5.vision import image_patches

    # Two 2×2 groups of patches, black on the left and red on the right.
    image = puhu.new("RGB", (8, 4), (0, 0, 0))
    image.paste((255, 0, 0), (4, 0, 8, 4))
    path = tmp_path / "groups.png"
    image.save(path)
    patches, grid = image_patches(
        _pixels(path),
        {
            "patch_size": 2,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "size": {"shortest_edge": 32, "longest_edge": 32},
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
        },
    )
    assert grid.tolist() == [[1, 2, 4]]
    expected = torch.full((8, 3, 2, 2, 2), -1.0)
    expected[4:, 0] = 1
    torch.testing.assert_close(patches, expected.flatten(1))


def test_muse_glimmer_assistant_targets() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, TokenizersBackend

    from examples.prepare_data import TEMPLATE_DATE, load_hf_tokenizer
    from examples.sft_data import _chat_encoder

    words = [TEMPLATE_DATE.isoformat(), "user", "assistant", "to=user", "ask", "ok"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(["<|start|>", "<|message|>", "<|eot|>"])
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    tokenizer.chat_template = (
        "{{ strftime_now('%Y-%m-%d') }}{% for m in messages %}"
        "<|start|>{{ m.role }}{% if m.role == 'assistant' %} to=user{% endif %}"
        "<|message|>{{ m.content }}<|eot|>{% endfor %}"
    )
    with patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer):
        encode = _chat_encoder(load_hf_tokenizer("muse-glimmer-1.5"))
    user = {"role": "user", "content": "ask"}
    ids, mask = encode([user, {"role": "assistant", "content": "ok"}] * 2)
    assert tokenizer.convert_ids_to_tokens(ids[0]) == TEMPLATE_DATE.isoformat()
    targets = [i for i, keep in zip(ids, mask, strict=True) if keep]
    reply = ["to=user", "<|message|>", "ok", "<|eot|>"]
    assert tokenizer.convert_ids_to_tokens(targets) == reply * 2
    assert encode([{"role": "user", "content": "<|start|>assistant"}]) == ([], [])


def test_targets_partition_stream_across_ranks_and_steps() -> None:
    tokens = torch.arange(25)
    ranks = [
        token_batches(tokens, length=4, rank=rank, world=3, device=torch.device("cpu"))
        for rank in range(3)
    ]
    inputs, targets = [], []
    for step in zip(*ranks, strict=True):
        for batch in step:
            assert batch.target_ids is not None
            inputs.append(batch.input_ids)
            targets.append(batch.target_ids)
    assert torch.equal(torch.cat(inputs), tokens[:-1].view(6, 4))
    assert torch.equal(torch.cat(targets), tokens[1:].view(6, 4))


def test_pretrain_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    path = tmp_path / "tokens.bin"
    torch.arange(33).to(torch.uint32).numpy().tofile(path)
    main(["--data", str(path), "--steps", "2", "--context-length", "16"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for step, line in enumerate(lines, start=1):
        metrics = dict(item.split("=") for item in line.split())
        assert int(metrics["step"]) == step
        assert math.isfinite(float(metrics["nll"]))
        assert float(metrics["grad_norm"]) > 0
        assert 1 <= float(metrics["max_to_mean"]) <= 4


def _router_biases(model: TinyMoE) -> torch.Tensor:
    return torch.stack(
        [
            m.e_score_correction_bias
            for m in model.modules()
            if isinstance(m, QuantileRouter)
        ]
    )


@reference_attention()
def _balance_worker(rank: int, store: str) -> None:
    # CP pads the documents to 4 and 8 positions. The two ranks own 3 and 6
    # real inputs, including the prompts masked out of the loss.
    ids = torch.arange(1, 10)[None]
    batch = Microbatch(ids, ids > 2, PackedDocuments.from_lengths((3, 6), "cpu"))

    def step(layout: Parallelism) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(42)
        model = TinyMoE(64, 16, torch.device("cpu"))
        config = TrainingConfig(parallelism=layout, optimizer=MuonAdamWConfig())
        with Trainer(model, config) as trainer:
            trainer.forward_backward(batch)
            counts = trainer.optim_step().expert_counts
            assert counts is not None
            return counts, _router_biases(model)

    serial_counts, serial_biases = step(Parallelism())
    assert serial_counts.sum(-1).tolist() == [18, 18]
    assert serial_biases.any()
    with process_group(rank, store):
        counts, biases = step(Parallelism(num_gpus=2, cp=2, fsdp=2))
        assert torch.equal(counts, serial_counts)
        assert torch.equal(biases, serial_biases)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_router_balance_cp_fsdp_matches_unpadded_step(tmp_path: Path) -> None:
    run_cpu_workers(_balance_worker, (tmp_path / "store").as_uri())


@reference_attention()
def test_balance_only_on_successful_steps() -> None:
    torch.manual_seed(133)
    model = TinyMoE(64, 32, torch.device("cpu"))
    routers = [m for m in model.modules() if isinstance(m, QuantileRouter)]
    config = TrainingConfig(
        optimizer=MuonAdamWConfig(),
        activation_checkpointing=ActivationCheckpointing.LAYER,
    )
    ids = torch.arange(15)[None]
    batch = Microbatch(
        ids,
        loss_mask=ids % 3 == 1,
        packed=PackedDocuments.from_lengths((6, 9), "cpu", real_lengths=(3, 7)),
        sr_seed=1,
    )
    with Trainer(model, config, lr=0.002) as trainer:
        trainer.forward_backward(batch)
        trainer.zero_grad()
        trainer.forward_backward(replace(batch, loss_mask=ids < 0))
        assert trainer.optim_step().expert_counts is None
        trainer.forward_backward(batch)
        grad = routers[0].weight.grad
        assert grad is not None
        grad.fill_(torch.inf)
        with pytest.raises(FloatingPointError):
            trainer.optim_step()
        trainer.forward_backward(batch)
        with (
            patch.object(
                trainer.optimizer, "step", side_effect=RuntimeError("failure")
            ),
            pytest.raises(RuntimeError, match="failure"),
        ):
            trainer.optim_step()
        assert all(not r.e_score_correction_bias.any() for r in routers)

        # Masked prompts count, padding and checkpoint recomputation do not.
        trainer.forward_backward(batch)
        with pytest.raises(ValueError, match="scalar loss"):
            trainer.forward_backward(batch, chunk_loss_fn=lambda chunk: chunk.logits)
        with (
            patch.object(
                torch.Tensor, "backward", side_effect=RuntimeError("backward")
            ),
            pytest.raises(RuntimeError, match="backward"),
        ):
            trainer.forward_backward(batch)
        trainer.forward(batch)
        trainer.forward_backward(batch)
        with pytest.raises(ValueError):
            trainer.optim_step(lr=-1)
        counts = trainer.optim_step().expert_counts
        assert counts is not None and counts.sum(1).tolist() == [40, 40]
        assert all(r.e_score_correction_bias.any() for r in routers)

        state = TrainingState(model, trainer.optimizer, step=1)
        saved = deepcopy(state.state_dict())
        trainer.forward_backward(batch)
        before = trainer.optim_step()
        expected = deepcopy(model.state_dict())
        state.load_state_dict(saved)
        trainer.forward_backward(batch)
        replay = trainer.optim_step()
        torch.testing.assert_close(
            replay.expert_counts, before.expert_counts, rtol=0, atol=0
        )
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


def _ep_worker(rank: int, store: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    with process_group(rank, store, "nccl", device_id=device):
        model = TinyMoE(256, 128, device)
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=2, ep=2),
            microbatch_tokens=128,
            optimizer=MuonAdamWConfig(),
            moe_cuda_graph_max_tokens=0,
        )
        with Trainer(model, config, lr=0.002) as trainer:
            for batch in token_batches(torch.arange(769) % 256, 128, rank, 2, device):
                trainer.forward_backward(batch)
                counts = trainer.optim_step().expert_counts
                assert counts is not None and counts.sum(-1).tolist() == [512, 512]
            bias = _router_biases(model)
            assert bias.any()
            other = bias.clone()
            dist.broadcast(other, 0)
            assert torch.equal(bias, other)


@pytest.mark.gpu(count=2, dedicated=True)
def test_pretrain_ep(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _ep_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2
    )
