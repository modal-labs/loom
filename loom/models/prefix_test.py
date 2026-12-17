"""Increasing a document's length must not change existing token scores."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom import Microbatch, Parallelism, Trainer, TrainingConfig
from loom.kernels.attention.cp_layout import (
    aligned_document_lengths,
    document_zigzag_spans,
)

from ._batch_invariance import ModelFactory
from .gpt_oss.batch_invariance_test import _model as gpt_oss
from .inkling2.batch_invariance_test import _model as inkling
from .qwen3.batch_invariance_test import _model as qwen3
from .qwen3_5.batch_invariance_test import _model as qwen35
from .qwen4.batch_invariance_test import _qwen4 as qwen4


def _compare(rank: int, url: str, factory: ModelFactory, ep: int, fsdp: int) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=url)
    try:
        device = torch.device("cuda", rank)
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=2, cp=2, ep=ep, fsdp=fsdp),
            head_chunk_size=128,
            microbatch_tokens=2048,
        )
        with Trainer(factory(device), config) as trainer:

            def scores(n: int) -> Tensor:
                ids = ((torch.arange(n, device=device) * 19 + 13) % 1024)[None]
                batch = Microbatch(ids, adapter_slots=ids.new_tensor([1]))
                output = trainer.forward(batch)
                lengths = aligned_document_lengths((n,), 4)
                spans = document_zigzag_spans(lengths, 2, rank)
                owned = torch.cat([torch.arange(i, j, device=device) for i, j in spans])
                full = output.new_zeros(sum(lengths))
                full[owned] = output[0]
                dist.all_reduce(full)
                return full[: n - 1]

            # Vary the cut inside a recurrent chunk, across an attention
            # tile and past the sliding window. Compare real predictions.
            expected = scores(1545)
            assert expected.isfinite().all() and expected.count_nonzero()
            for n in (65, 127, 129, 273, 513, 1031, 1438):
                torch.testing.assert_close(scores(n), expected[: n - 1], atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(sm=(100, 103), count=2, dedicated=True)
@pytest.mark.parametrize(
    ("factory", "ep", "fsdp"),
    [
        pytest.param(qwen3, 1, 2, id="qwen3"),
        pytest.param(partial(qwen3, fp8=True), 1, 2, id="qwen3-fp8"),
        pytest.param(qwen35, 1, 2, id="qwen3.5"),
        pytest.param(partial(qwen35, moe=True), 2, 2, id="qwen3.5-moe"),
        pytest.param(qwen4, 2, 2, id="qwen4"),
        pytest.param(gpt_oss, 2, 2, id="gpt-oss"),
        pytest.param(inkling, 2, 1, id="inkling"),
    ],
)
def test_prefix_scores(
    tmp_path: Path, factory: ModelFactory, ep: int, fsdp: int
) -> None:
    mp.spawn(
        _compare, args=((tmp_path / "store").as_uri(), factory, ep, fsdp), nprocs=2
    )
