from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from loom import DType, Parallelism, TrainingConfig
from loom._testing import run_cpu_workers
from loom.engine import _deterministic_training, _reduce_and_clip
from loom.layers.linear import LoRALinear
from loom.models._testing import process_group
from loom.models.moe import ExpertBank
from loom.optimizer import (
    AdamW,
    AdamWConfig,
    MuonAdamW,
    MuonAdamWConfig,
    Optimizer,
    OptimizerConfig,
)
from loom.optimizer.muon import _POLAR_EXPRESS, _direction, muon_buckets
from loom.optimizer.sharding import local, optimizer_shards
from loom.train import temporary_update, training_optimizer
from loom.training_state import TrainingState


@torch.no_grad()
def _reference_step(p: Tensor, momentum: Tensor) -> None:
    if p.grad is None:
        return
    momentum.lerp_(p.grad, 1 - 0.95)
    # Evaluate the reference one projection at a time.
    x = p.grad.lerp(momentum, 0.95).bfloat16()
    x = x / (1.01 * x.norm() + 1e-7)
    if p.size(0) > p.size(1):
        x = x.T
    for a, b, c in _POLAR_EXPRESS:
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    if p.size(0) > p.size(1):
        x = x.T
    p.mul_(1 - 0.01 * 0.01).add_(x, alpha=-0.01 * 0.2 * math.sqrt(max(p.shape)))


def _check_muon_weight(weight: Tensor, master: Tensor, reference: Tensor) -> None:
    # BF16 addmm can round differently from the batched update.
    torch.testing.assert_close(master, reference, rtol=0, atol=2e-4)
    torch.testing.assert_close(weight, master.bfloat16(), rtol=0, atol=0)


def test_polar_express_on_uneven_singular_values() -> None:
    # The exact polar factor of a positive diagonal matrix is the identity.
    x = torch.logspace(0, -2, 64).diag().bfloat16()
    identity = torch.eye(64)
    assert (_direction(x, False).float() - identity).norm() < 0.1 * identity.norm()


def test_muon_and_adamw_match_reference() -> None:
    torch.manual_seed(7)
    model = nn.ModuleDict(
        {
            "embed": nn.Embedding(8, 4),
            "up": nn.Linear(4, 6),
            "down": nn.Linear(6, 4),
            "norm": nn.LayerNorm(4),
            "lm_head": nn.Linear(4, 8),
        }
    ).bfloat16()
    reference = deepcopy(model).float()
    opt = MuonAdamWConfig().build(model, lr=0.01)
    matrices = ("up.weight", "down.weight")
    momenta = {
        name: torch.zeros_like(reference.get_parameter(name)) for name in matrices
    }
    others = [p for name, p in reference.named_parameters() if name not in matrices]
    adam = torch.optim.AdamW(others, lr=0.01, foreach=False)

    opt.step()
    assert not opt.state
    for step in range(4):
        for name, p in model.named_parameters():
            q = reference.get_parameter(name)
            if step == 1 and name == "up.weight":
                p.grad = q.grad = None
            else:
                p.grad = torch.randn_like(p, dtype=torch.float32)
                q.grad = p.grad.float()
        opt.step()
        adam.step()
        for name, p in model.named_parameters():
            q = reference.get_parameter(name)
            state = dict(opt.state[p])
            master = state.pop("master")
            if name in matrices:
                _reference_step(q, momenta[name])
                _check_muon_weight(p, master, q)
                torch.testing.assert_close(
                    state["momentum_buffer"], momenta[name], rtol=0, atol=0
                )
            else:
                torch.testing.assert_close(p, q.bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(master, q, rtol=0, atol=0)
                torch.testing.assert_close(state, adam.state[q], rtol=0, atol=0)
    assert opt.state[model.get_parameter("up.weight")]["step"].item() == 3
    assert opt.state[model.get_parameter("down.weight")]["step"].item() == 4


def test_muon_updates_each_expert_and_projection_independently() -> None:
    torch.manual_seed(8)
    bank = ExpertBank(4, 6, 3, dtype=torch.bfloat16, zero=True).requires_grad_()
    opt = MuonAdamWConfig().build(bank, lr=0.01)
    gate_up, down = bank.gate_up_proj, bank.down_proj

    def split(gate_up: Tensor, down: Tensor) -> list[Tensor]:
        return [*gate_up[:, 0::2], *gate_up[:, 1::2], *down]

    matrices = [nn.Parameter(m.float()) for m in split(gate_up, down)]
    momenta = [torch.zeros_like(q) for q in matrices]
    for _ in range(3):
        gate_up.grad = torch.randn_like(gate_up, dtype=torch.float32)
        down.grad = torch.randn_like(down, dtype=torch.float32)
        for q, grad in zip(matrices, split(gate_up.grad, down.grad), strict=True):
            q.grad = grad.float()
        opt.step()
        masters = split(opt.state[gate_up]["master"], opt.state[down]["master"])
        for p, master, q, buf in zip(
            split(gate_up, down), masters, matrices, momenta, strict=True
        ):
            _reference_step(q, buf)
            _check_muon_weight(p, master, q)


@pytest.mark.gpu
def test_muon_expert_directions_replay() -> None:
    torch.manual_seed(71)
    with _deterministic_training():
        # Exercise both orientations and a tile boundary inside a gate/up bank.
        for shape, gated in (((3, 576, 384), True), ((3, 384, 288), False)):
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            x[0].zero_()
            y = _direction(x, gated)
            assert torch.equal(
                y.view(torch.int16), _direction(x, gated).view(torch.int16)
            )
            assert not y[0].count_nonzero()
            ref = _direction(x.float(), gated)
            assert (y.float() - ref).norm() < 0.02 * ref.norm()


@pytest.mark.parametrize(
    ("config", "lora"),
    [
        (AdamWConfig(), True),
        (AdamWConfig(moment_dtype=DType.BF16), False),
        (MuonAdamWConfig(), False),
    ],
)
def test_optimizer_config_build(config: OptimizerConfig, lora: bool) -> None:
    assert TrainingConfig(optimizer=config).optimizer.supports_lora() is lora
    model = nn.Linear(4, 6, dtype=torch.bfloat16)
    opt = config.build(model, lr=0.01)
    expected = MuonAdamW if isinstance(config, MuonAdamWConfig) else AdamW
    assert isinstance(opt, Optimizer)
    assert not isinstance(opt, torch.optim.AdamW)
    assert type(opt) is expected
    with temporary_update(model, opt) as scratch:
        assert type(scratch) is expected
    model(torch.ones(1, 4, dtype=torch.bfloat16)).sum().backward()
    opt.step()
    assert opt.state[model.weight]["step"] == 1


def test_muon_rejects_lora() -> None:
    model = nn.Sequential(LoRALinear(nn.Linear(4, 6), rank=2))
    with pytest.raises(ValueError, match="MuonAdamW requires full fine-tuning"):
        training_optimizer(
            model, torch.device("cpu"), 0.01, optimizer=MuonAdamWConfig()
        )


def test_tied_embedding_stays_on_adamw_and_zero_matrix_is_finite() -> None:
    embed = nn.Embedding(6, 4)
    tied = nn.Linear(4, 6, bias=False)
    tied.weight = embed.weight
    hidden = nn.Linear(4, 4, bias=False)
    model = nn.ModuleList([embed, tied, hidden])
    opt = MuonAdamWConfig().build(model, lr=1e-5)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    before = hidden.weight.detach().clone()
    opt.step()
    assert "exp_avg_sq" in opt.state[tied.weight]
    assert "momentum_buffer" in opt.state[hidden.weight]
    torch.testing.assert_close(
        hidden.weight, before * (1 - 1e-5 * 0.01), rtol=0, atol=0
    )


def _state(model: nn.Module, layout: Parallelism = Parallelism()) -> TrainingState:
    return TrainingState(
        model, MuonAdamWConfig().build(model, 0.01, parallelism=layout)
    )


def _compare(state: TrainingState, reference: TrainingState) -> None:
    assert state.step == reference.step
    for name, p in state.model.named_parameters():
        q = reference.model.get_parameter(name)
        actual = {"weight": p, **state.optimizer.state[p]}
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


def _reshard_worker(rank: int, root: Path) -> None:
    torch.manual_seed(15)
    # Three matrices per shape leave one idle rank. The final weight splits
    # over uneven rows with FSDP and even columns with ZeRO-1.
    shapes = [(4, 8), (8, 4)] * 3 + [(4, 5)]
    model = nn.Sequential(*(nn.Linear(i, o, dtype=torch.bfloat16) for i, o in shapes))
    reference = _state(deepcopy(model))
    banks = [
        _state(ExpertBank(4, 5, n, dtype=torch.bfloat16, zero=True).requires_grad_())
        for n in (2, 3)
    ]
    with process_group(rank, (root / "store").as_uri()):
        previous = None
        for fsdp in (2, 1, 2):
            state = _state(deepcopy(model), Parallelism(num_gpus=2, fsdp=fsdp))
            if fsdp == 2:
                weight = state.model.get_parameter(f"{len(model) - 1}.weight")
                assert isinstance(weight, DTensor)
                assert weight.to_local().shape == (3 - rank, 4)
            if previous is not None:
                path = root / f"resume-{fsdp}"
                dcp.save({"train": previous}, checkpoint_id=path)
                dcp.load({"train": state}, checkpoint_id=path)
                _compare(state, reference)
            grad = (torch.arange(20).view(4, 5) * (state.step + 3) % 13 - 6).bfloat16()
            for job in (reference, state):
                job.optimizer.zero_grad()
                job.model(torch.eye(4, dtype=torch.bfloat16)).backward(grad)
                job.optimizer.step()
                job.step += 1
            _compare(state, reference)
            previous = state

        # Two experts split on the expert axis. Three force a split across
        # projection rows, bisecting an interleaved gate/up pair.
        for bank in banks:
            sharded = _state(deepcopy(bank.model), Parallelism(num_gpus=2))
            for job in (bank, sharded):
                for p in job.model.parameters():
                    p.grad = (torch.arange(p.numel()).view(p.shape) % 13 - 6).float()
                job.optimizer.step()
                job.step += 1
            _compare(sharded, bank)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_muon_matches_whole_matrix_across_resharding(tmp_path: Path) -> None:
    run_cpu_workers(_reshard_worker, tmp_path)


def _graph_worker(rank: int, store: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(71 + rank)
    # Three experts force ZeRO-1 to split projection rows across the two ranks.
    model = nn.Sequential(
        nn.Linear(256, 512, dtype=torch.bfloat16, device=device),
        nn.Linear(256, 512, dtype=torch.bfloat16, device=device),
        ExpertBank(
            256, 384, 3, dtype=torch.bfloat16, device=device, zero=True
        ).requires_grad_(),
    )
    reference = deepcopy(model)
    layout = Parallelism(num_gpus=2)
    replays: list[torch.cuda.CUDAGraph] = []
    with (
        process_group(rank, store, "nccl", device_id=device),
        _deterministic_training(),
        torch.cuda.graphs.register_graph_replay_start_hook(replays.append),
    ):
        eager = MuonAdamWConfig().build(reference, 1e-3, parallelism=layout)
        opt = MuonAdamWConfig().build(model, 1e-3, parallelism=layout)
        pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
        for step in range(1, 11):
            if step == 7:
                # Replace the optimizer state after capture to expose stale pointers.
                opt.load_state_dict(deepcopy(opt.state_dict()))
            for p, q in pairs:
                if step == 5 and p is model[0].weight:
                    p.grad = q.grad = None
                else:
                    p.grad = torch.randn_like(p, dtype=torch.float32)
                    q.grad = p.grad.clone()
            for module, optimizer in ((reference, eager), (model, opt)):
                for group in optimizer.param_groups:
                    group["lr"] = 1e-3 / step
                _reduce_and_clip(
                    module,
                    optimizer,
                    [list(module.parameters())],
                    {0: 1.0},
                    max_grad_norm=step / 4,
                )
                if optimizer is eager:
                    with patch("loom.optimizer.muon._compiled_direction", _direction):
                        optimizer.step()
                else:
                    optimizer.step()
            for p, q in pairs:
                assert torch.equal(p.view(torch.int16), q.view(torch.int16))
                actual, expected = opt.state[p], eager.state[q]
                assert actual.keys() == expected.keys()
                for key in actual:
                    a, b = local(actual[key]), local(expected[key])
                    assert a.dtype == b.dtype == torch.float32
                    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), key
        # Eager fallback and recapturing every step would also match bitwise.
        assert len(replays) > len(set(replays))


@pytest.mark.gpu(count=2, dedicated=True)
def test_muon_cuda_graphs_match_eager_zero1(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _graph_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2
    )


def _offload_worker(rank: int, store: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(71)
    reference = nn.Sequential(
        *(
            nn.Linear(320, n, bias=False, dtype=torch.bfloat16, device=device)
            for n in (512, 512, 512, 513)
        )
    )
    model = deepcopy(reference)
    config = MuonAdamWConfig()
    serial = config.build(reference, 1e-4)
    with (
        process_group(rank, store, "nccl", device_id=device),
        _deterministic_training(),
    ):
        opt = config.build(
            model,
            1e-4,
            parallelism=Parallelism(num_gpus=2, fsdp=2),
            offload_optimizer_state=0.5,
        )
        assert isinstance(opt, MuonAdamW) and opt.offloaded
        pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
        for _ in range(3):
            for p, q in pairs:
                assert isinstance(p, DTensor)
                q.grad = torch.randn_like(q, dtype=torch.float32)
                p.grad = distribute_tensor(
                    q.grad, p.device_mesh, p.placements, src_data_rank=None
                )
            serial.step()
            opt.step()
            opt.synchronize_offload()
            for p, q in pairs:
                assert isinstance(p, DTensor)
                assert torch.equal(p.to_local(), q.chunk(2)[rank])
                for name in ("momentum_buffer", "master"):
                    part = opt.state[p][name].to_local()
                    assert part.is_cpu == (p in opt.offloaded)
                    whole = serial.state[q][name]
                    assert torch.equal(part.cpu(), whole.chunk(2)[rank].cpu())


@pytest.mark.gpu(count=2, dedicated=True)
def test_muon_fsdp_offload_matches_whole_matrix(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _offload_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2
    )


def _mixed_dtype_worker(rank: int, store: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    with process_group(rank, store, world_size=4):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "fsdp"))[
            "fsdp"
        ]
        # The BF16 pair crosses the bucket limit only on the long shard.
        # Use meta tensors to exercise the real 128 MiB boundary without storage.
        with torch.device("meta"):
            weights = [
                torch.empty(4, 4),
                *(torch.empty(n, 8192, dtype=torch.bfloat16) for n in (4097, 4096)),
            ]
        params = [
            nn.Parameter(distribute_tensor(p, mesh, [Shard(0)], src_data_rank=None))
            for p in weights
        ]
        shards = optimizer_shards(nn.ParameterList(params), params, set(), set())
        order = [
            p.size(0) for _, batch in muon_buckets(list(params), shards) for p in batch
        ]
        orders = [None] * 4
        dist.all_gather_object(orders, order)
        assert len(shards) == 3 and all(o == order for o in orders)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_muon_mixed_dtype_collective_order(tmp_path: Path) -> None:
    run_cpu_workers(_mixed_dtype_worker, (tmp_path / "store").as_uri(), nprocs=4)
