"""Compare replicated and hybrid-sharded AdamW against a serial FP32 update."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom import Parallelism, Trainer, TrainingConfig
from loom._testing import run_cpu_workers
from loom.flops import FlopBatch, FlopCount
from loom.kernels.mxfp8_wire import pack_mxfp8, unpack_mxfp8
from loom.parallelism import ExpertParallel
from loom.train import LossReduction
from loom.training_state import TrainingState


class _Model(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dense = nn.Parameter(torch.arange(25, dtype=dtype).view(5, 5) / 32)
        self.expert = nn.Parameter(torch.arange(32, dtype=dtype).view(8, 4) / 32)
        self.gain = nn.Parameter(torch.ones(3))
        self.expert_parallel: ExpertParallel | None = None

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        return FlopCount()

    def configure_expert_parallel(self, ep: ExpertParallel, **kwargs: int) -> None:
        self.expert_parallel = ep
        self.expert = nn.Parameter(self.expert.chunk(2)[ep.group.rank()])

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.expert,)

    def forward(self, rank: int) -> Tensor:
        # Only one replica contributes to each expert and the FP32 gain.
        loss = (self.dense[::2].sum() - self.dense[1::2].sum()) * (rank + 1)
        if rank < 2:
            bank = self.expert if self.expert_parallel else self.expert.chunk(2)[rank]
            loss = loss + bank.sum() * (rank + 1)
        if rank == 3 or self.dense.dtype == torch.float32:
            # FSDP also shards the gain when all parameters are FP32.
            loss = loss + self.gain.sum() * (rank == 3)
        return loss


def _compare(
    rank: int, layout: Parallelism, dtype: torch.dtype, *, compress: bool = False
) -> None:
    model, ref = _Model(dtype), _Model(torch.float32)
    adam = torch.optim.AdamW(ref.parameters(), lr=0.01, foreach=False)
    config = TrainingConfig(
        parallelism=layout,
        fsdp_all_gather="mxfp8" if compress else "native",
        fsdp_reduce_scatter="mxfp8_a2a" if compress else None,
    )
    with Trainer(model, config, lr=0.01, loss_reduction=LossReduction.SUM) as trainer:
        for _ in range(2):
            model(rank).backward()
            adam.zero_grad()
            for peer in range(layout.num_gpus):
                ref(peer).backward()
            with patch.object(
                dist, "all_to_all_single", wraps=dist.all_to_all_single
            ) as a2a:
                norm = trainer.optim_step(max_grad_norm=1.0).grad_norm
            assert a2a.call_count == (2 if compress else 0)  # dense and expert replicas
            expected_norm = nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
            assert norm == pytest.approx(expected_norm.item())
            adam.step()

        if compress or dtype == torch.bfloat16:
            # Native FSDP resumes directly from the exact FP32 model keys.
            saved = TrainingState(model, trainer.optimizer).state_dict()
            for name in ("dense", "expert"):
                assert "master" not in saved["optimizer"]["state"][name]
                assert torch.equal(
                    saved["model"][name].full_tensor(), ref.get_parameter(name)
                )

        local_size = total_size = 0
        for name, p in model.named_parameters():
            q = ref.get_parameter(name)
            actual = {"weight": p, **trainer.optimizer.state[p]}
            weight = q.detach().to(p.dtype, copy=True)
            compressed = compress and p.ndim == 2
            if compressed:
                # Each FSDP/EP shard splits across two owners, by column for
                # the uneven dense matrix and by row for the expert bank.
                dim = 1 if name == "dense" else 0
                for shard in weight.chunk(2):
                    for part in shard.movedim(dim, 0).chunk(2):
                        packed = pack_mxfp8(part.reshape(1, -1))
                        part.copy_(unpack_mxfp8(packed, part.numel()).view_as(part))
            expected = {"weight": weight, **adam.state[q]}
            if p.dtype != q.dtype or compressed:
                expected["master"] = q
            for key, value in actual.items():
                if key not in ("weight", "step"):
                    local_size += value.to_local().numel()
                    total_size += expected[key].numel()
                if isinstance(value, DTensor):
                    actual[key] = value.full_tensor()
                if name == "expert" and layout.ep > 1 and value.ndim:
                    expected[key] = expected[key].chunk(layout.ep)[rank % layout.ep]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Exactly one copy of the master and moments across the whole world.
        size = torch.tensor(local_size)
        dist.all_reduce(size)
        assert size.item() == total_size


def _worker(rank: int, store: str) -> None:
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4)
    try:
        _compare(rank, Parallelism(num_gpus=4), torch.float32)
        with patch("loom.hardware.require_peer_access"):
            layout = Parallelism(num_gpus=4, fsdp=2, ep=2)
            _compare(rank, layout, torch.bfloat16)
            for dtype in (torch.bfloat16, torch.float32):
                _compare(rank, layout, dtype, compress=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_distributed_optimizer_matches_serial_adamw(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "store").as_uri(), nprocs=4)
