from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom._testing import run_cpu_workers
from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.linear import Linear
from loom.models import build_model
from loom.models.moe import ExpertBank
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.numerics import DType
from loom.optimizer import AdamWConfig, MuonAdamWConfig
from loom.optimizer.sharding import block_shard_dims, local
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import TrainingConfig, training_optimizer

from ._testing import process_group
from .mxfp8 import configure_mxfp8_training


def test_training_precision_selects_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_model(
        "qwen3.5-35b-a3b",
        device="meta",
        dtype=torch.bfloat16,
        weights="pretrained",
        lora_rank=0,
    )
    assert isinstance(model, Qwen3_5Moe)
    original = dict(model.named_parameters())
    modules = dict(model.named_modules())
    with pytest.raises(ValueError, match="Blackwell"):
        configure_mxfp8_training(model, enabled=True)
    monkeypatch.setattr("loom.models.mxfp8.training_gpu_family", lambda _: "blackwell")
    configure_mxfp8_training(model, enabled=True)
    assert dict(model.named_parameters()) == original
    assert dict(model.named_modules()) == modules
    prefix = "model.language_model.layers.0."
    proj = modules[prefix + "linear_attn.in_proj_qkv"]
    assert (
        isinstance(proj, Linear) and proj.mxfp8_training and proj.grad_key is not None
    )
    model.configure_training(TrainingConfig(training_precision=DType.MXFP8))
    bank = model.expert_banks()[0]
    assert bank.moe_plan is not None
    assert bank.moe_plan.operand_formats == (DType.MXFP8, DType.MXFP8)
    assert bank.grad_key is not None
    configure_mxfp8_training(model, enabled=False)
    assert bank.moe_plan is None
    assert all(
        p.forward != DType.MXFP8 for p in configure_parameter_numerics(model).values()
    )
    configure_mxfp8_training(model, enabled=True)
    training_optimizer(model, torch.device("meta"), 1e-3)
    assert dict(model.named_parameters()) == original
    metrics = model.expert_precision(pretrained=True)
    assert metrics["resident_dtype"] == DType.MXFP8
    n = metrics["logical_projection_elements"]
    assert isinstance(n, int) and metrics["resident_projection_bytes"] == n + n // 1024
    # Removing the rounding key must leave the chosen arithmetic intact.
    proj.grad_key = bank.grad_key = None
    layout = Parallelism(num_gpus=4, fsdp=2)
    policies = configure_parameter_numerics(model, parallelism=layout)
    for name in (
        "linear_attn.in_proj_qkv.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ):
        policy = policies[prefix + name]
        assert policy.storage == DType.MXFP8
        assert policy.gradient == DType.FP32
        assert policy.forward_all_gather == DType.MXFP8
        assert policy.gradient_reduce_scatter == DType.FP32
        assert policy.gradient_all_reduce is None
        assert policy.forward == policy.backward == DType.MXFP8
    for name in (
        "lm_head.weight",
        prefix + "mlp.gate.weight",
        prefix + "linear_attn.in_proj_a.weight",
    ):
        assert policies[name].forward == DType.BF16


def test_mxfp8_requires_full_training() -> None:
    model = build_model("qwen3.5-4b", device="meta", weights="pretrained", lora_rank=8)
    with pytest.raises(ValueError, match="without LoRA"):
        configure_mxfp8_training(model, enabled=True)
    with pytest.raises(ValueError, match="training_precision"):
        TrainingConfig(training_precision=DType.NVFP4)


class _Projections(nn.Module):
    """A dense weight and an expert bank in one FSDP unit."""

    def __init__(self, width: int, hidden: int, experts: int) -> None:
        super().__init__()
        self.proj = Linear(width, hidden)
        self.proj.mxfp8_training = True
        self.experts = ExpertBank(hidden, width, experts).requires_grad_()
        self.experts.forward_dtype = DType.MXFP8
        for p in self.parameters():
            nn.init.normal_(p, std=0.05)

    def forward(self, x: Tensor, cu: Tensor) -> Tensor:
        from loom.kernels.moe.weights.mxfp8_training import mxfp8_project

        gate = mxfp8_project(self.proj(x), self.experts.gate_up_proj, cu)
        a, b = gate.chunk(2, -1)
        return mxfp8_project(a * b, self.experts.down_proj, cu)


def test_mxfp8_placement_checks_both_splits() -> None:
    # Splitting rows first would leave only two tiles in either direction.
    block = (32, 32)
    assert block_shard_dims((128, 64), block, fsdp=2, replicas=4) == (1, 0)
    # Qwen3-4B has 304×80 tiles. Neither axis can split 32 ways.
    shape = (9728, 2560)
    assert block_shard_dims(shape, block, fsdp=16, replicas=2) == (0, 1)
    with pytest.raises(ValueError, match=r"MXFP8.*\(9728, 2560\).*FSDP=32"):
        block_shard_dims(shape, block, fsdp=32, replicas=1)


def _placement_worker(rank: int, store: str) -> None:
    with process_group(rank, store, world_size=4):
        block, head = _Projections(64, 64, 2), Linear(64, 96)
        model = nn.Sequential(block, head).bfloat16()
        opt = AdamWConfig().build(
            model, 1e-3, parallelism=Parallelism(num_gpus=4, fsdp=2)
        )
        # FSDP prefers whole experts, then rows. ZeRO-1 splits the remaining columns.
        assert local(block.experts.down_proj).shape == (1, 64, 64)
        shard = local(block.proj.weight)
        assert isinstance(shard, BlockScaledTensor) and shard.shape == (32, 64)
        assert local(opt.preserved_masters[block.proj.weight]).shape == (32, 32)
        assert not isinstance(local(head.weight), BlockScaledTensor)

        for fsdp in (4, 2, 1):
            bad = Linear(96, 64, dtype=torch.bfloat16)
            bad.mxfp8_training = True
            layout = Parallelism(num_gpus=4, fsdp=fsdp)
            error = rf"MXFP8.*\(64, 96\).*FSDP={fsdp}.*ZeRO-1={layout.dense_replicas}"
            with pytest.raises(ValueError, match=error):
                AdamWConfig().build(bad, 1e-3, parallelism=layout)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_mxfp8_fsdp_and_optimizer_placement(tmp_path: Path) -> None:
    run_cpu_workers(_placement_worker, (tmp_path / "store").as_uri(), nprocs=4)


def _worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    with process_group(rank, f"file://{store}", "nccl", device_id=device):
        for fsdp, config, width, hidden, experts in (
            # With one expert, gate/up splits rows and both other weights split columns.
            (2, AdamWConfig(moment_dtype=DType.BF16), 128, 96, 1),
            (1, AdamWConfig(), 128, 96, 2),
            (1, MuonAdamWConfig(), 128, 96, 2),
            (2, MuonAdamWConfig(), 96, 128, 2),
        ):
            torch.manual_seed(123)
            model = _Projections(width, hidden, experts).to(device, torch.bfloat16)
            reference = deepcopy(model).float()
            opt = config.build(
                model,
                1e-3,
                device=device,
                parallelism=Parallelism(num_gpus=2, fsdp=fsdp),
                offload_optimizer_state=float(fsdp == 2),
            )
            pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
            assert all(isinstance(local(p), BlockScaledTensor) for p, _ in pairs)
            opt.initialize_device_state()
            for p, state in opt.state.items():
                assert state["master"] is opt.preserved_masters[p]
            x = torch.randn(147, width, device=device, dtype=torch.bfloat16)
            offsets = [0, len(x)] if experts == 1 else [0, 43, len(x)]
            cu = torch.tensor(offsets, device=device, dtype=torch.int32)
            dy = torch.randn(len(x), hidden, device=device, dtype=x.dtype)
            for _ in range(2):
                # Compare persistent codes to casting the FP32 masters on demand.
                a, b = x.detach().requires_grad_(), x.detach().requires_grad_()
                out, expected = model(a, cu), reference(b, cu)
                out.backward(dy)
                expected.backward(dy)
                torch.testing.assert_close(
                    (out, a.grad), (expected, b.grad), rtol=0, atol=0
                )
                for p, ref in pairs:
                    g = p.grad
                    assert g is not None and g.dtype == torch.float32
                    grad = g.full_tensor() if isinstance(g, DTensor) else g
                    assert ref.grad is not None and torch.equal(grad, ref.grad)
                opt.step()
                opt.zero_grad()
                reference.zero_grad()
                opt.synchronize_offload()
                for p, ref in pairs:
                    master = opt.state[p]["master"]
                    if fsdp == 2:
                        assert local(master).is_pinned()
                    ref.detach().copy_(master.to(device).full_tensor())


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_mxfp8_sharded_training(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)
