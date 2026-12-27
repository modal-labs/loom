"""Check exact weight gathers and mixed gradient reduction on both source ranks."""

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
from loom.engine import _moe_replay
from loom.kernels.bf16_grad import accumulate_bf16
from loom.kernels.mxfp8_wire import pack_mxfp8
from loom.kernels.rounding import RoundingKey, RoundingStream
from loom.numerics import DType
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_fsdp_transport, configure_parameter_numerics
from loom.train import temporary_update, training_optimizer


@pytest.mark.parametrize("dtype", [DType.MXFP8, DType.BF16])
def test_seeded_wire_regions_round_independently(dtype: DType) -> None:
    from loom.fsdp_collectives import AllToAllReduceScatter

    key = RoundingKey(19)
    # Two identical halves of halfway values should round independently.
    scatter = AllToAllReduceScatter.from_fsdp(
        [(63, True)] * 2, key, "fsdp:layer:0", dtype
    )
    values = torch.full((1, 126), 1.0625 if dtype == DType.MXFP8 else 1 + 1 / 256)
    packed = scatter._pack(values, 1)
    if dtype == DType.BF16:
        assert packed.shape == (1, 252)
        bf16 = packed.view(torch.bfloat16)
        assert ((bf16 == 1) | (bf16 == 1 + 1 / 128)).all()
    assert not torch.equal(*packed.chunk(2, dim=1))
    assert torch.equal(packed, scatter._pack(values, 1))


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
    torch.manual_seed(59 + dist.get_rank())
    model = nn.Linear(128, 256, device=device, dtype=torch.bfloat16)
    policies = configure_fsdp_transport(model, layout, reduce_scatter="fp32")
    assert policies["weight"].gradient == DType.BF16
    assert policies["weight"].gradient_reduce_scatter == DType.FP32
    layout.configure_fsdp(model)
    x = torch.ones(1, 128, device=device, dtype=torch.bfloat16)
    with patch.object(
        dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
    ) as reduce:
        model(x).sum().backward()
    assert reduce.call_count == 1
    assert reduce.call_args.kwargs["input"].dtype == torch.float32
    assert reduce.call_args.kwargs["output"].dtype == torch.float32
    assert isinstance(model.weight, DTensor) and isinstance(model.weight.grad, DTensor)
    torch.testing.assert_close(
        model.weight.grad.to_local(), torch.ones_like(model.weight.to_local())
    )

    # The exact sum lies a quarter of a BF16 spacing above 1.
    with _moe_replay(model, 19 + dist.get_rank()):
        model(x / 512).sum().backward()
    grad = model.weight.grad.to_local()
    assert grad.dtype == torch.bfloat16
    up = grad == 1 + 1 / 128
    assert ((grad == 1) | up).all()
    assert up.float().mean().item() == pytest.approx(0.25, abs=0.025)
    if layout.dense_replicas > 1:
        # Replicas of an already reduced shard must round identically.
        replicas = model.weight.device_mesh.get_group("replicate")
        first = grad.clone()
        dist.broadcast(first, group=replicas, group_src=0)
        assert torch.equal(first, grad)


def _check_packed_projection(layout: Parallelism, device: torch.device) -> None:
    from loom._testing import small_gpt_oss_config
    from loom.hardware import training_gpu_family
    from loom.kernels.moe.torch_mlp import _reference_projection, is_native_weight
    from loom.kernels.moe.weights.blockscaled import NativePeerWeight
    from loom.models.gpt_oss.packed_test import make_packed
    from loom.models.moe import ExpertBank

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
                self.bank.forward_dtype = DType.MXFP4

        def expert_banks(self) -> tuple[ExpertBank]:
            return (self.bank,)

        def forward(self, x: Tensor, cu: Tensor) -> Tensor:
            down = self.bank.operands()[1]
            if is_native_weight(down):
                assert isinstance(down, NativePeerWeight)
                assert down.weight_format == DType.MXFP4
                self.operand = weakref.ref(down.forward_operand.qdata)
                return down.project(x, cu)
            return _reference_projection(x, down, cu[1:])

    # Three experts on two ranks require interleaving the gathered rows
    # within each expert. Both widths also need partial W4A8 tiles.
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


def _wire_oracle(
    rank: int, root: Path, backend: str, world_size: int = 2, dtype: DType = DType.MXFP8
) -> None:
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        init_method=(root / "init").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        layout = Parallelism(num_gpus=world_size, fsdp=2)
        _check_fp32_reduction(layout, device)
        if layout.dense_replicas > 1:
            return  # The packed wire oracle below models two source ranks.
        torch.manual_seed(91)
        model = _Layer().to(device)
        ref = _Layer().to(device)
        ref.load_state_dict(model.state_dict())
        policies = configure_fsdp_transport(
            model, layout, reduce_scatter=f"{dtype}_a2a"
        )
        assert policies["by_row"].forward_all_gather == DType.NVFP4
        assert policies["bias"].forward_all_gather == DType.FP32
        assert policies["bias"].gradient_reduce_scatter == DType.FP32
        assert policies["weight"].forward_all_gather == DType.FP32
        assert policies["weight"].gradient_reduce_scatter == dtype
        assert policies["frozen"].forward_all_gather == DType.BF16
        assert policies["frozen"].gradient_reduce_scatter is None
        _, optimizer = training_optimizer(model, device, 0.001, parallelism=layout)
        assert configure_parameter_numerics(model) == policies
        assert isinstance(model.by_expert, DTensor) and isinstance(
            model.by_row, DTensor
        )
        assert model.by_expert.placements == (Shard(0),)
        assert model.by_row.placements == (Shard(1),)

        def check_gathered(layer: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            for name in ("weight", "bias", "frozen"):
                actual = getattr(layer, name)
                expected = getattr(ref, name)
                assert actual.dtype == expected.dtype
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            for name in ("by_expert", "by_row"):
                actual = getattr(layer, name).parts
                expected = getattr(ref, name).parts
                for a, b in zip(actual, expected, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

        model.register_forward_pre_hook(check_gathered)

        # The last shard has one padded row. Quantization starts at each shard boundary.
        def exchange_gradient(t: Tensor, key: RoundingKey) -> Tensor:
            rows = nn.functional.pad(t, (0, 0, 0, 1)).view(2, -1)
            if dtype == DType.BF16:
                draws = key.draws(RoundingStream.GRAD_REDUCE_SCATTER)
                rounded = accumulate_bf16(rows, None, draws)
                return rounded.float().view(-1, t.size(1))[: t.size(0)]
            packed = pack_mxfp8(rows, key=key)
            n = rows.size(1)
            codes = packed[:, :n].view(torch.float8_e4m3fn).float()
            scales = packed[:, n:].view(torch.float8_e8m0fnu).float()
            unpacked = codes * scales.repeat_interleave(32, dim=1)[:, :n]
            return unpacked.view(-1, t.size(1))[: t.size(0)]

        expected = []
        xs, dys = (
            torch.randn(2, 5, 11, device=device),
            torch.randn(2, 5, 9, device=device),
        )
        for peer in range(2):
            x = xs[peer].detach().requires_grad_()
            y = ref(x)
            dx, dw, db = torch.autograd.grad(y, (x, ref.weight, ref.bias), dys[peer])
            key = RoundingKey(123, device, rank=peer).site("fsdp::0:0")
            expected.append((y.detach(), dx, exchange_gradient(dw, key), db))
        with temporary_update(model, optimizer) as scratch, _moe_replay(model, 123):
            x = xs[rank].detach().requires_grad_()
            y = model(x)
            y.backward(dys[rank])
            torch.testing.assert_close(y, expected[rank][0], rtol=0, atol=0)
            torch.testing.assert_close(x.grad, expected[rank][1], rtol=0, atol=0)
            for i, p in enumerate((model.weight, model.bias), start=2):
                mean = (expected[0][i] + expected[1][i]) / 2
                assert isinstance(p.grad, DTensor)
                torch.testing.assert_close(p.grad.full_tensor(), mean, rtol=0, atol=0)
            scratch.step()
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
@pytest.mark.parametrize("dtype", [DType.MXFP8, DType.BF16])
def test_mixed_wire_format(tmp_path: Path, backend: str, dtype: DType) -> None:
    if backend == "nccl":
        mp.spawn(_wire_oracle, args=(tmp_path, backend, 2, dtype), nprocs=2)
    else:
        run_cpu_workers(_wire_oracle, tmp_path, backend, 2, dtype)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_hsdp_replicas_round_identically(tmp_path: Path) -> None:
    run_cpu_workers(_wire_oracle, tmp_path, "gloo", 4, nprocs=4)
