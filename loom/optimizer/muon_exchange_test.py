"""Compare ZeRO-1 Muon to a serial update and count the work across replicas."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom import Parallelism
from loom._testing import run_cpu_workers
from loom.models._testing import process_group
from loom.models.moe import ExpertBank
from loom.optimizer import MuonAdamWConfig, muon
from loom.optimizer.sharding import local
from loom.parallelism import ExpertParallel


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Five matrices on four ranks, then columns split into [2, 2, 1, 0].
        self.dense = nn.ModuleList(nn.Linear(5, n, bias=False) for n in [7] * 5 + [2])
        # With two replicas, the first banks split between a gate and its up
        # row. The last bank splits evenly into complete pairs.
        self.banks = nn.ModuleList(
            ExpertBank(h, width, experts, zero=True).requires_grad_()
            for h, width, experts in [(5, 3, 6), (5, 3, 6), (8, 4, 2)]
        )
        self.expert_parallel: ExpertParallel | None = None

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.banks.parameters())


def _worker(rank: int, store: str) -> None:
    torch.manual_seed(713)
    model = _Model().bfloat16()
    reference = deepcopy(model)
    config = MuonAdamWConfig()
    serial = config.build(reference, lr=0.01)
    layout = Parallelism(num_gpus=4, ep=2)
    with process_group(rank, store, world_size=layout.num_gpus):
        ep = layout.create_expert_groups()
        assert ep is not None
        model.expert_parallel = ep
        owner = ep.group.rank()
        experts = 0
        for bank in model.banks:
            assert isinstance(bank, ExpertBank)
            experts += bank.total_experts
            size = bank.total_experts // layout.ep
            bank.shard(owner * size, (owner + 1) * size)
        opt = config.build(model, lr=0.01, parallelism=layout)
        assert opt.shards

        def owned(x: Tensor) -> Tensor:
            return x.chunk(layout.ep)[owner] if x.ndim == 3 else x

        pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
        for step in range(3):
            for p, q in pairs:
                if step == 1 and p is model.dense[1].weight:
                    p.grad = q.grad = None
                    continue
                # Only the owned slice contains a valid gradient after reduce-scatter.
                q.grad = torch.randn_like(q, dtype=torch.float32)
                p.grad = torch.full_like(p, torch.nan, dtype=torch.float32)
                shard = opt.shards[p]
                shard.view(p.grad).copy_(shard.view(owned(q.grad)))
            serial.step()
            with (
                patch.object(
                    muon, "_orthogonalize", wraps=muon._orthogonalize
                ) as polar,
                patch.object(
                    dist, "all_to_all_single", wraps=dist.all_to_all_single
                ) as exchange,
            ):
                opt.step()

            for p, q in pairs:
                assert torch.equal(p.view(torch.int16), owned(q).view(torch.int16))
                assert opt.state[p].keys() == serial.state[q].keys()
                for key, value in serial.state[q].items():
                    actual = local(opt.state[p][key])
                    expected = opt.shards[p].view(owned(value)) if value.ndim else value
                    assert actual.dtype == expected.dtype == torch.float32
                    assert torch.equal(
                        actual.view(torch.int32), expected.view(torch.int32)
                    ), key

            # Orthogonalize each logical projection once. Dispatch and return
            # each active BF16 element exactly once, including uneven splits.
            shapes = [m.shape for call in polar.call_args_list for m in call.args[0]]
            # Five 7×5 matrices leave the next 2×5 matrix to rank 1.
            # Skip one gradient on step 1 and ownership wraps to rank 0.
            next_owner = 0 if step == 1 else 1
            assert shapes.count((7, 5)) == 1 + int(rank < next_owner)
            assert shapes.count((2, 5)) == int(rank == next_owner)
            packets = [call.args[1] for call in exchange.call_args_list]
            assert all(x.dtype == torch.bfloat16 for x in packets)
            counts = torch.tensor([len(shapes), sum(x.numel() for x in packets)])
            dist.all_reduce(counts)
            dense = sum(p.grad is not None for p in reference.dense.parameters())
            weights = sum(q.numel() for _, q in pairs if q.grad is not None)
            assert counts.tolist() == [dense + 3 * experts, 2 * weights], counts


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_muon_exchange_matches_serial(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "store").as_uri(), nprocs=4)
