"""Check a mixed wire format against explicit quantization on both source ranks."""

from __future__ import annotations

import weakref
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Shard

from loom._testing import run_cpu_workers
from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.kernels.quantization.mxfp8_wire import pack_mxfp8, unpack_mxfp8
from loom.kernels.rounding_rng import SeedGenerator
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_fsdp_transport, configure_parameter_numerics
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


def _check_fp32_reduction(layout: Parallelism, device: torch.device) -> None:
    # Observe the actual collective. The optimizer sees BF16 leaf gradients
    # even though FSDP reduces those gradients in FP32.
    model = nn.Linear(3, 4, device=device, dtype=torch.bfloat16)
    policies = configure_fsdp_transport(model, layout, reduce_scatter="fp32")
    assert policies["weight"].gradient == DType.BF16
    assert policies["weight"].gradient_reduce_scatter == DType.FP32
    layout.configure_fsdp(model)
    with patch.object(
        dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
    ) as reduce:
        model(torch.ones(1, 3, device=device, dtype=torch.bfloat16)).sum().backward()
    assert reduce.call_count == 1
    assert reduce.call_args.kwargs["input"].dtype == torch.float32
    assert reduce.call_args.kwargs["output"].dtype == torch.float32
    assert isinstance(model.weight, DTensor) and isinstance(model.weight.grad, DTensor)
    torch.testing.assert_close(
        model.weight.grad.to_local(), torch.ones_like(model.weight.to_local())
    )


def _check_packed_projection(layout: Parallelism, device: torch.device) -> None:
    from loom._testing import small_gpt_oss_config
    from loom.hardware import training_gpu_family
    from loom.kernels.moe.torch_mlp import ReloadableWeight, _ReferencePacked
    from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
    from loom.models.gpt_oss.packed import PackedExperts
    from loom.models.gpt_oss.packed_test import make_packed

    if device.type == "cuda" and training_gpu_family(device) != "blackwell":
        return

    class Projection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            config = small_gpt_oss_config()
            config.hidden_size, config.intermediate_size = 224, 352
            config.num_local_experts = 3
            self.bank = make_packed(config).to(device)
            if device.type == "cuda":
                self.bank.forward_dtype = DType.MXFP8

        def expert_banks(self) -> tuple[PackedExperts]:
            return (self.bank,)

        def forward(self, x: Tensor, cu: Tensor) -> Tensor:
            down = self.bank.native_projections()[1]
            if isinstance(down, NativeMXFP8Weight):
                self.operand = weakref.ref(down.forward_operand.qdata)
                return down.project(x, cu)
            if isinstance(down, ReloadableWeight):
                return _ReferencePacked.apply(x, down, cu[1:])
            assert isinstance(down, Tensor)
            return nn.functional.grouped_mm(x, down.mT, offs=cu[1:])

    # Reuse the ragged native MXFP8 test's GEMM shapes. Three experts on two
    # ranks also require interleaving the gathered rows within each expert.
    torch.manual_seed(35)
    model = Projection()
    x = torch.randn(299, 352, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(299, 224, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 117, 117, 299], device=device, dtype=torch.int32)
    reference = model(x, cu)
    (dx,) = torch.autograd.grad(reference, x, dy)
    layout.configure_fsdp(model)
    y = model(x, cu)
    assert isinstance(model.bank.down_proj, DTensor)
    if device.type == "cuda":
        assert model.operand() is None
    y.backward(dy)
    torch.testing.assert_close(y, reference, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, dx, rtol=0, atol=0)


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
        layout = Parallelism(num_gpus=2, fsdp=2)
        _check_fp32_reduction(layout, device)
        torch.manual_seed(91)
        model = _Layer().to(device)
        ref = _Layer().to(device)
        ref.load_state_dict(model.state_dict())
        policies = configure_fsdp_transport(
            model, layout, all_gather="mxfp8", reduce_scatter="mxfp8_a2a"
        )
        assert policies["by_row"].forward_all_gather == DType.NVFP4
        assert policies["bias"].forward_all_gather == DType.FP32
        assert policies["bias"].gradient_reduce_scatter == DType.FP32
        assert policies["frozen"].forward_all_gather == DType.MXFP8
        assert policies["frozen"].gradient_reduce_scatter is None
        _, optimizer = training_optimizer(model, device, 0.001, parallelism=layout)
        assert configure_parameter_numerics(model) == policies
        cursor = model.fsdp_rounding_rng.state_dict()
        assert isinstance(model.by_expert, DTensor) and isinstance(
            model.by_row, DTensor
        )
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
            unpacked = unpack_mxfp8(
                pack_mxfp8(rows, rng=rng), rows.size(1), dtype=t.dtype
            )
            return unpacked.view(-1, t.size(1))[: t.size(0)]

        with torch.no_grad():
            ref.weight.copy_(exchange(ref.weight))
            ref.frozen.copy_(exchange(ref.frozen))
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
                assert isinstance(p.grad, DTensor)
                torch.testing.assert_close(p.grad.full_tensor(), mean, rtol=0, atol=0)
            assert model.fsdp_rounding_rng.state_dict()["block_offset"] > 0
            scratch.step()
        assert model.fsdp_rounding_rng.state_dict() == cursor
        _check_packed_projection(layout, device)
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
        pytest.param("nccl", marks=pytest.mark.gpu(count=2, dedicated=True)),
    ],
)
def test_mixed_mxfp8_wire_format(tmp_path: Path, backend: str) -> None:
    if backend == "nccl":
        mp.spawn(_wire_oracle, args=(tmp_path, backend), nprocs=2)
    else:
        run_cpu_workers(_wire_oracle, tmp_path, backend)
