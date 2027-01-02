"""Pretrain a small mixture of experts on a flat stream of token IDs."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

from loom import Microbatch, Parallelism, Trainer, TrainingConfig

# isort: split

import torch
import torch.distributed as dist
from torch import Tensor, nn
from transformers import Qwen3Config

from loom.flops import FlopBatch, FlopCount
from loom.hardware import training_gpu_family
from loom.layers import QuantileRouter
from loom.models.moe import ExpertBank, RoutedModel
from loom.models.qwen3.model import Qwen3
from loom.optimizer import MuonAdamWConfig
from loom.train import training_device


class SparseMLP(nn.Module):
    def __init__(self, config: Qwen3Config, experts: int, top_k: int) -> None:
        super().__init__()
        self.router = QuantileRouter(
            config.hidden_size, experts, top_k, gain=0.5, dtype=torch.bfloat16
        )
        self.experts = ExpertBank(
            config.hidden_size,
            config.intermediate_size // top_k,
            experts,
            dtype=torch.bfloat16,
        ).requires_grad_()
        for weight in self.experts.parameters():
            nn.init.normal_(weight, std=config.initializer_range)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.flatten(0, 1)
        weights, ids = self.router(rows)
        return self.experts(rows, ids, weights).reshape_as(x)


class TinyMoE(RoutedModel, Qwen3):
    """Keep Qwen3 attention and replace each dense MLP with two active experts."""

    _top_k = 2
    num_experts = 8

    def __init__(
        self, vocab_size: int, context_length: int, device: torch.device
    ) -> None:
        config = Qwen3Config(
            vocab_size=vocab_size,
            max_position_embeddings=context_length,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=128,
            use_cache=False,
        )
        super().__init__(config, device=device, dtype=torch.bfloat16)
        with torch.device(device):
            for layer in self.decoder_layers():
                layer.set_submodule(
                    "mlp", SparseMLP(config, self.num_experts, self._top_k)
                )

    def configure_training(self, config: TrainingConfig) -> None:
        self._configure_experts(config, lazy_cpu=True)

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        # The active experts together have the original MLP width.
        cfg = self.backbone.config
        return super().flop_count(batch) + batch.gemm(
            batch.tokens * cfg.num_hidden_layers,
            cfg.hidden_size,
            self.num_experts,
            input_grad=batch.train_base,
            weight_grad=batch.train_base,
        )


def token_batches(
    tokens: Tensor, length: int, rank: int, world: int, device: torch.device
) -> Iterator[Microbatch]:
    # Neighboring rows share one read-ahead token. Each target occurs exactly once.
    rows = tokens.unfold(0, length + 1, length)
    for step, row in enumerate(rows[rank::world]):
        ids = row.to(device=device, dtype=torch.long)
        yield Microbatch(ids[None, :-1], target_ids=ids[None, 1:], sr_seed=step)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="raw uint32 token IDs (default: counting sequence)"
    )
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--context-length", type=int, default=128, help="targets per rank per step"
    )
    parser.add_argument(
        "--ep", type=int, default=1, help="expert parallelism across NVLink peers"
    )
    args = parser.parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    length = args.context_length
    if args.steps < 1 or length < 2 or args.vocab_size < 2:
        parser.error(
            "expected steps >= 1, context length >= 2 and vocabulary size >= 2"
        )
    use_cuda = training_gpu_family(0) is not None
    if args.ep > 1 and not use_cuda:
        parser.error("expert parallelism requires supported GPUs")

    size = args.steps * world * length + 1
    if args.data is None:
        tokens = torch.arange(size) % args.vocab_size
    else:
        if args.data.stat().st_size < size * 4:
            parser.error(
                f"need at least {size} uint32 tokens including the last target"
            )
        tokens = torch.from_file(str(args.data), size=size, dtype=torch.uint32)
        if tokens.numpy().max() >= args.vocab_size:
            parser.error("token IDs must be smaller than --vocab-size")

    config = TrainingConfig(
        parallelism=Parallelism(num_gpus=world, ep=args.ep),
        microbatch_tokens=length,
        optimizer=MuonAdamWConfig(),
        moe_cuda_graph_max_tokens=0,
    )
    runtime = training_device() if use_cuda else nullcontext(torch.device("cpu"))
    with runtime as device:
        torch.manual_seed(42)
        model = TinyMoE(args.vocab_size, length, device)
        with Trainer(model, config, lr=0.002) as trainer:
            rank = dist.get_rank() if dist.is_initialized() else 0
            batches = token_batches(tokens, length, rank, world, device)
            for step, batch in enumerate(batches, start=1):
                loss = trainer.forward_backward(batch).loss
                metrics = trainer.optim_step(max_grad_norm=1.0)
                if world > 1:
                    dist.all_reduce(loss)
                if rank == 0:
                    counts = metrics.expert_counts
                    assert counts is not None
                    load = counts.max() / counts.float().mean()
                    print(
                        f"step={step} nll={loss / (world * length):.4f} "
                        f"grad_norm={metrics.grad_norm:.4f} max_to_mean={load:.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
