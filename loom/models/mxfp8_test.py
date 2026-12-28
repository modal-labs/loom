from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers.linear import Linear
from loom.models import build_model
from loom.models.moe import ExpertBank
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.numerics import DType
from loom.optimizer import AdamW, AdamWConfig, MuonAdamWConfig
from loom.optimizer.sharding import local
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

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.proj = Linear(width, hidden)
        self.proj.mxfp8_training = True
        self.experts = ExpertBank(hidden, width, 2).requires_grad_()
        self.experts.forward_dtype = DType.MXFP8
        for p in self.parameters():
            nn.init.normal_(p, std=0.05)

    def forward(self, x: Tensor, cu: Tensor) -> Tensor:
        from loom.kernels.moe.weights.mxfp8_training import mxfp8_project

        gate = mxfp8_project(self.proj(x), self.experts.gate_up_proj, cu)
        a, b = gate.chunk(2, -1)
        return mxfp8_project(a * b, self.experts.down_proj, cu)


def _worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    with process_group(rank, f"file://{store}", "nccl", device_id=device):
        for fsdp, config in (
            (2, AdamWConfig(moment_dtype=DType.BF16)),
            (1, AdamWConfig()),
            (1, MuonAdamWConfig()),
            (2, MuonAdamWConfig()),
        ):
            torch.manual_seed(123)
            # ZeRO-1 must shard columns to avoid splitting a 32-row tile.
            width, hidden = (128, 96) if fsdp == 1 else (96, 128)
            model = _Projections(width, hidden).to(device, torch.bfloat16)
            reference = deepcopy(model).float()
            opt = config.build(
                model,
                1e-3,
                device=device,
                parallelism=Parallelism(num_gpus=2, fsdp=fsdp),
                offload_optimizer_state=float(fsdp == 2),
            )
            assert isinstance(opt, AdamW)
            pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
            assert all(isinstance(local(p), BlockScaledTensor) for p, _ in pairs)
            opt.initialize_device_state()
            for p, state in opt.state.items():
                assert state["master"] is opt.preserved_masters[p]
            x = torch.randn(147, width, device=device, dtype=torch.bfloat16)
            cu = torch.tensor([0, 43, len(x)], device=device, dtype=torch.int32)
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
