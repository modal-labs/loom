"""Compare sharded hybrid Muon updates with whole-matrix updates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom import MuonAdamWConfig, Parallelism
from loom._testing import run_cpu_workers
from loom.models.moe import ExpertBank
from loom.train import training_optimizer
from loom.training_state import TrainingState


def _state(
    layout: Parallelism, *, experts: int = 0, stack: bool = False
) -> TrainingState:
    torch.manual_seed(15)
    if experts:
        model = ExpertBank(
            4, 5, experts, dtype=torch.bfloat16, zero=True
        ).requires_grad_()
    elif stack:
        shapes = [(4, 8), (8, 4)] * 3 + [(4, 5)]
        model = nn.Sequential(
            *(nn.Linear(i, o, dtype=torch.bfloat16) for i, o in shapes)
        )
    else:
        model = nn.Linear(4, 5, dtype=torch.bfloat16)
    return TrainingState(
        *training_optimizer(
            model,
            torch.device("cpu"),
            0.01,
            parallelism=layout,
            optimizer=MuonAdamWConfig(),
        )
    )


def _update(state: TrainingState) -> None:
    # All ranks see the same exact gradients. The identity input makes each
    # column of the matrix gradient one row of the upstream gradient.
    state.optimizer.zero_grad(set_to_none=True)
    grad = (torch.arange(20).view(4, 5) * (state.step + 3) % 13 - 6).bfloat16()
    state.model(torch.eye(4, dtype=torch.bfloat16)).backward(grad)
    state.optimizer.step()
    state.step += 1


def _compare(state: TrainingState, reference: TrainingState) -> None:
    assert state.step == reference.step
    for name, p in state.model.named_parameters():
        q = reference.model.get_parameter(name)
        actual: dict[str, Tensor] = {"weight": p, **state.optimizer.state[p]}
        expected = {"weight": q, **reference.optimizer.state[q]}
        assert actual["master"].dtype == torch.float32
        assert actual["step"].item() == state.step
        if p.ndim > 1:
            momentum = actual["momentum_buffer"]
            assert isinstance(momentum, DTensor) and momentum.dtype == torch.float32
            assert momentum.to_local().numel() < p.numel()
        else:
            assert "exp_avg" in actual and "exp_avg_sq" in actual
        for key, value in actual.items():
            if isinstance(value, DTensor):
                actual[key] = value.full_tensor()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _worker(rank: int, root: Path) -> None:
    # Construct whole-matrix optimizers before any replica group exists.
    reference = _state(Parallelism())
    stack = _state(Parallelism(), stack=True)
    banks = {n: _state(Parallelism(), experts=n) for n in (2, 3)}
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        state = _state(Parallelism(num_gpus=2, fsdp=2))
        weight = state.model.get_parameter("weight")
        assert isinstance(weight, DTensor)
        assert weight.to_local().shape == (3 - rank, 4)
        _update(reference)
        _update(state)
        _compare(state, reference)

        # FSDP splits the five rows unevenly. ZeRO-1 instead splits the four
        # columns evenly. The next update must use the same complete matrix.
        for fsdp in (1, 2):
            path = root / f"resume-{fsdp}"
            dcp.save({"train": state}, checkpoint_id=path)
            state = _state(Parallelism(num_gpus=2, fsdp=fsdp))
            dcp.load({"train": state}, checkpoint_id=path)
            _compare(state, reference)
            _update(reference)
            _update(state)
            _compare(state, reference)

        # Three matrices of each even shape leave an incomplete group on two
        # ranks. The last projection has an uneven row split.
        sharded = _state(Parallelism(num_gpus=2, fsdp=2), stack=True)
        for _ in range(3):
            _update(stack)
            _update(sharded)
            _compare(sharded, stack)

        # Two experts split on the expert axis. Three force a split across
        # projection rows, bisecting an interleaved gate/up pair.
        for n, bank in banks.items():
            sharded = _state(Parallelism(num_gpus=2), experts=n)
            for job in (bank, sharded):
                for p in job.model.parameters():
                    values = torch.arange(p.numel()).view(p.shape) % 13 - 6
                    p.grad = values.float()
                job.optimizer.step()
                job.step += 1
            _compare(sharded, bank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_muon_matches_whole_matrix_across_resharding(tmp_path: Path) -> None:
    run_cpu_workers(_worker, tmp_path)


def _cuda_worker(rank: int, store: str) -> None:
    from copy import deepcopy

    from loom.engine import _deterministic_training
    from loom.optimizer import MuonAdamW

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(71)
    # One full exchange and one with an idle rank, plus an uneven projection.
    reference = nn.Sequential(
        *(
            nn.Linear(128, n, bias=False, dtype=torch.bfloat16, device=device)
            for n in (128, 128, 128, 129)
        )
    )
    model = deepcopy(reference)
    _, serial = training_optimizer(reference, device, 1e-4, optimizer=MuonAdamWConfig())
    dist.init_process_group("nccl", init_method=store, rank=rank, world_size=2)
    try:
        sharded, opt = training_optimizer(
            model,
            device,
            1e-4,
            optimizer=MuonAdamWConfig(),
            parallelism=Parallelism(num_gpus=2, fsdp=2),
            offload_optimizer_state=0.5,
        )
        assert isinstance(opt, MuonAdamW) and opt.offloaded
        with _deterministic_training():
            for _ in range(3):
                for p, q in zip(
                    sharded.parameters(), reference.parameters(), strict=True
                ):
                    assert isinstance(p, DTensor)
                    q.grad = torch.randn_like(q, dtype=torch.float32)
                    p.grad = DTensor.from_local(
                        q.grad.chunk(2)[rank],
                        p.device_mesh,
                        p.placements,
                        shape=p.shape,
                        stride=p.stride(),
                    )
                serial.step()
                opt.step()
                opt.synchronize_offload()
                for p, q in zip(
                    sharded.parameters(), reference.parameters(), strict=True
                ):
                    assert isinstance(p, DTensor)
                    torch.testing.assert_close(
                        p.to_local(), q.chunk(2)[rank], rtol=0, atol=0
                    )
                    for name in ("momentum_buffer", "master"):
                        part = opt.state[p][name].to_local()
                        assert part.is_cpu == (p in opt.offloaded)
                        whole = serial.state[q][name]
                        torch.testing.assert_close(
                            part.cpu(), whole.chunk(2)[rank].cpu(), rtol=0, atol=0
                        )
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True)
def test_muon_fsdp_offload_matches_whole_matrix(tmp_path: Path) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_cuda_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)


def _mixed_dtype_worker(rank: int, store: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard

    from loom.optimizer.muon import muon_buckets
    from loom.optimizer.sharding import optimizer_shards

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "fsdp"))[
            "fsdp"
        ]

        def projection(rows: int, cols: int, dtype: torch.dtype) -> nn.Parameter:
            n, _ = Shard.local_shard_size_and_offset(rows, 2, mesh.get_local_rank())
            # Exercise the actual 128 MiB bucket boundary with scalar storage.
            shard = torch.zeros(1, dtype=dtype).expand(n, cols)
            return nn.Parameter(
                DTensor.from_local(
                    shard,
                    mesh,
                    (Shard(0),),
                    shape=torch.Size((rows, cols)),
                    stride=(cols, 1),
                )
            )

        params = [
            projection(4, 4, torch.float32),
            projection(4097, 8192, torch.bfloat16),
            projection(4096, 8192, torch.bfloat16),
        ]
        model = nn.ParameterList(params)
        shards = optimizer_shards(model, params, set(), set())
        # The BF16 pair fits in one bucket only on the short shard. Both
        # ranks must gather the same matrix when they cross that boundary.
        order = [
            p.size(0) for _, batch in muon_buckets(list(params), shards) for p in batch
        ]
        orders = [None] * 4
        dist.all_gather_object(orders, order)
        assert len(shards) == 3 and all(o == order for o in orders)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_muon_mixed_dtype_collective_order(tmp_path: Path) -> None:
    run_cpu_workers(_mixed_dtype_worker, (tmp_path / "store").as_uri(), nprocs=4)
