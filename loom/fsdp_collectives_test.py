"""Check a mixed wire format against explicit quantization on both source ranks."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.distributed.tensor import Shard

from loom._testing import run_cpu_workers
from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.kernels.mxfp8_wire import pack_mxfp8, unpack_mxfp8
from loom.kernels.rounding_rng import SeedGenerator
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import temporary_update, training_optimizer


def _packed(experts: int) -> nn.Parameter:
    bank = BlockScaledTensor(
        torch.randint(256, (experts, 2, 8), dtype=torch.uint8),
        torch.randn(experts, 2, 1).to(torch.float8_e4m3fn),
        torch.randn(experts),
        format=DType.NVFP4,
    )
    return nn.Parameter(bank, requires_grad=False)


class _Layer(BlockScaledModule):
    def __init__(self) -> None:
        super().__init__()
        self.frozen = nn.Parameter(
            torch.randn(7, 11, dtype=torch.bfloat16), requires_grad=False
        )
        self.by_expert = _packed(2)
        self.by_row = _packed(3)
        self.weight = nn.Parameter(torch.randn(9, 11))
        self.bias = nn.Parameter(torch.randn(9))

    def forward(self, x: Tensor) -> Tensor:
        return (
            x @ self.weight.T
            + self.bias
            + (x @ self.frozen.float().T).sum(1, keepdim=True)
        )


def _wire_oracle(rank: int, root: Path, backend: str) -> None:
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        init_method=(root / "init").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        torch.manual_seed(91)
        model = _Layer().to(device)
        ref = _Layer().to(device)
        ref.load_state_dict(model.state_dict())
        layout = Parallelism(num_gpus=2, fsdp=2)
        rules = {
            "weight": {
                "forward_all_gather": "mxfp8",
                "gradient_reduce_scatter": "mxfp8",
            }
        }
        policies = configure_parameter_numerics(model, rules, parallelism=layout)
        _, optimizer = training_optimizer(model, device, 0.001, parallelism=layout)
        assert configure_parameter_numerics(model) == policies
        cursor = model.fsdp_rounding_rng.state_dict()
        assert model.by_expert.placements == (Shard(0),)
        assert model.by_row.placements == (Shard(1),)

        def check_packed(layer: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            for name in ("by_expert", "by_row"):
                actual = getattr(layer, name).parts
                expected = getattr(ref, name).parts
                for a, b in zip(actual, expected, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

        model.register_forward_pre_hook(check_packed)

        # The last shard has one padded row. Quantization starts at each shard boundary.
        def exchange(t: Tensor, rng: SeedGenerator | None = None) -> Tensor:
            rows = nn.functional.pad(t, (0, 0, 0, 1)).view(2, -1)
            return unpack_mxfp8(pack_mxfp8(rows, rng=rng), rows.size(1)).view(10, 11)[
                :9
            ]

        with torch.no_grad():
            ref.weight.copy_(exchange(ref.weight))
        expected = []
        xs, dys = (
            torch.randn(2, 5, 11, device=device),
            torch.randn(2, 5, 9, device=device),
        )
        for peer in range(2):
            x = xs[peer].detach().requires_grad_()
            y = ref(x)
            dx, dw, db = torch.autograd.grad(y, (x, ref.weight, ref.bias), dys[peer])
            rng = SeedGenerator(cursor["seed"] ^ rank ^ peer, device)
            expected.append((y.detach(), dx, exchange(dw, rng), db))
        with temporary_update(model, optimizer) as scratch:
            x = xs[rank].detach().requires_grad_()
            y = model(x)
            y.backward(dys[rank])
            torch.testing.assert_close(y, expected[rank][0], rtol=0, atol=0)
            torch.testing.assert_close(x.grad, expected[rank][1], rtol=0, atol=0)
            for i, p in enumerate((model.weight, model.bias), start=2):
                mean = (expected[0][i] + expected[1][i]) / 2
                torch.testing.assert_close(p.grad.full_tensor(), mean, rtol=0, atol=0)
            assert model.fsdp_rounding_rng.state_dict()["block_offset"] > 0
            scratch.step()
        assert model.fsdp_rounding_rng.state_dict() == cursor
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "gloo",
            marks=pytest.mark.skipif(
                not dist.is_gloo_available(), reason="requires Gloo"
            ),
        ),
        pytest.param("nccl", marks=pytest.mark.gpu(count=2)),
    ],
)
def test_mixed_mxfp8_wire_format(tmp_path: Path, backend: str) -> None:
    if backend == "nccl":
        mp.spawn(_wire_oracle, args=(tmp_path, backend), nprocs=2)
    else:
        run_cpu_workers(_wire_oracle, tmp_path, backend)
