from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.layers.linear import Linear
from loom.models import build_model
from loom.models.moe import ExpertBank
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from loom.numerics import DType
from loom.optimizer import AdamW, AdamWConfig, MuonAdamWConfig
from loom.optimizer.sharding import local
from loom.parallelism import Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import TrainingConfig, temporary_update, training_optimizer
from loom.training_state import TrainingState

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
    assert all(
        bank.forward_dtype == DType.MXFP8 and bank.grad_key is not None
        for bank in model.expert_banks()
    )
    prefix = "model.language_model.layers.0."
    proj = modules[prefix + "linear_attn.in_proj_qkv"]
    assert (
        isinstance(proj, Linear) and proj.mxfp8_training and proj.grad_key is not None
    )
    model.configure_training(TrainingConfig(training_precision=DType.MXFP8))
    bank = model.expert_banks()[0]
    assert bank.moe_plan is not None
    assert bank.moe_plan.weight_format == bank.moe_plan.activation_format == DType.MXFP8
    assert bank.grad_key is not None
    configure_mxfp8_training(model, enabled=False)
    assert bank.moe_plan is None
    assert all(
        p.forward != DType.MXFP8 for p in configure_parameter_numerics(model).values()
    )
    configure_mxfp8_training(model, enabled=True)
    training_optimizer(model, torch.device("meta"), 1e-3)
    assert dict(model.named_parameters()) == original
    assert model.expert_precision(pretrained=True)["resident_dtype"] == DType.MXFP8
    # Removing the rounding key must leave the chosen arithmetic intact.
    proj.grad_key = model.expert_banks()[0].grad_key = None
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


def _pack(x: torch.Tensor) -> BlockScaledTensor:
    return BlockScaledTensor.quantize(x, DType.MXFP8, block_shape=(32, 32))


def test_idle_expert_has_dense_zero_gradient() -> None:
    from loom.kernels.moe.torch_mlp import empty_expert_output

    weight = _pack(torch.randn(2, 64, 32)).requires_grad_()
    x = torch.empty(0, 32, dtype=torch.bfloat16, requires_grad=True)
    dx, dw = torch.autograd.grad(empty_expert_output(x, weight).sum(), (x, weight))
    assert dx.shape == x.shape
    torch.testing.assert_close(dw, torch.zeros(weight.shape, dtype=torch.float32))


def test_mxfp8_state_dict_uses_registered_parameter() -> None:
    layer = BlockScaledModule()
    layer.weight = torch.nn.Parameter(_pack(torch.randn(32, 32)), requires_grad=False)
    assert layer.state_dict().keys() == {"weight_blocks", "weight_scales"}
    layer.weight.requires_grad_()
    state = layer.state_dict()
    assert state.keys() == {"weight"} and not state["weight"].requires_grad


@pytest.mark.parametrize("fmt", [DType.MXFP8, DType.MXFP4])
def test_rowwise_packed_weights_stay_frozen(fmt: DType) -> None:
    weight = BlockScaledTensor.quantize(torch.randn(32, 32), fmt)
    with pytest.raises(ValueError):
        weight.requires_grad_()


def test_packed_column_shard_is_a_view() -> None:
    master = torch.randn(96, 128)
    weight = _pack(master).requires_grad_()
    shard = weight.detach().narrow(1, 64, 64)
    assert isinstance(shard, BlockScaledTensor)
    assert shard.blocks.is_set_to(weight.blocks[:, 64:])
    assert shard.scales.is_set_to(weight.scales[:, 2:])
    master[:, 64:].mul_(-2)
    shard.copy_(master[:, 64:])
    expected = _pack(master)
    assert torch.equal(
        weight.blocks.view(torch.uint8), expected.blocks.view(torch.uint8)
    )
    assert torch.equal(weight.scales, expected.scales)
    with pytest.raises(ValueError, match="align"):
        weight.narrow(1, 16, 64)


def test_gpt_oss_expert_storage_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    from loom._testing import build_test_gpt_oss

    model = build_test_gpt_oss(lora_rank=0, dtype=torch.bfloat16)
    monkeypatch.setattr("loom.models.mxfp8.training_gpu_family", lambda _: "blackwell")
    configure_mxfp8_training(model, enabled=True)
    dense = model.expert_precision(pretrained=True)
    elements = dense["logical_projection_elements"]
    assert isinstance(elements, int)
    assert dense["resident_dtype"] == DType.BF16
    assert dense["resident_projection_bytes"] == 2 * elements

    bank = model.expert_banks()[0]
    fallback = deepcopy(bank.down_proj)
    training_optimizer(model, torch.device("cpu"), 1e-3)
    packed = model.expert_precision(pretrained=True)
    assert packed["resident_dtype"] == DType.MXFP8
    assert packed["resident_projection_bytes"] == elements + elements // 1024

    bank.down_proj = fallback
    mixed = model.expert_precision(pretrained=True)
    assert mixed["resident_dtype"] == (DType.MXFP8, DType.BF16)
    codes = elements - fallback.numel()
    assert mixed["resident_projection_bytes"] == codes + codes // 1024 + fallback.nbytes


def test_mxfp8_requires_full_training() -> None:
    model = build_model("qwen3.5-4b", device="meta", weights="pretrained", lora_rank=8)
    with pytest.raises(ValueError, match="without LoRA"):
        configure_mxfp8_training(model, enabled=True)
    with pytest.raises(ValueError, match="training_precision"):
        TrainingConfig(training_precision=DType.NVFP4)


class _Projections(torch.nn.Module):
    """Exercise both expert weights and a dense weight in the same FSDP unit."""

    def __init__(
        self, device: torch.device, *, width: int = 96, hidden: int = 128
    ) -> None:
        super().__init__()
        self.proj = Linear(width, hidden, device=device, dtype=torch.bfloat16)
        self.experts = ExpertBank(hidden, width, 2, device=device, dtype=torch.bfloat16)
        self.mxfp8_training = True
        self.proj.mxfp8_training = True
        self.experts.forward_dtype = DType.MXFP8
        self.requires_grad_(True)
        for p in self.parameters():
            torch.nn.init.normal_(p, std=0.05)

    def forward(self, x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        from loom.kernels.moe.weights.mxfp8_training import mxfp8_project

        gate, down = self.experts.operands()
        assert isinstance(gate, torch.Tensor) and isinstance(down, torch.Tensor)
        a, b = mxfp8_project(self.proj(x), gate, cu).chunk(2, -1)
        return mxfp8_project(a * b, down, cu)


def _worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    try:
        for fsdp, config in (
            (2, AdamWConfig(moment_dtype=DType.BF16)),
            (1, AdamWConfig()),
            (1, MuonAdamWConfig()),
            (2, MuonAdamWConfig()),
        ):
            torch.manual_seed(123)
            # In ZeRO-1 the 96 output rows would split a 32-row tile.
            width, hidden = (128, 96) if fsdp == 1 else (96, 128)
            model = _Projections(device, width=width, hidden=hidden)
            # Compare the persistent codes with casting FP32 on each projection.
            reference = deepcopy(model).float()
            _, opt = training_optimizer(
                model,
                device,
                1e-3,
                parallelism=Parallelism(num_gpus=2, fsdp=fsdp),
                offload_optimizer_state=float(fsdp == 2),
                optimizer=config,
            )
            assert isinstance(opt, AdamW)
            assert all(
                isinstance(local(p), BlockScaledTensor) for p in model.parameters()
            )
            opt.initialize_device_state()
            for p, state in opt.state.items():
                assert state["master"] is opt.preserved_masters[p]
            x = torch.randn(
                147, width, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            cu = torch.tensor([0, 43, len(x)], device=device, dtype=torch.int32)
            dy = torch.randn(147, hidden, device=device, dtype=torch.bfloat16)
            for _ in range(2):
                out = model(x, cu)
                out.backward(dy)
                ref_x = x.detach().requires_grad_()
                expected = reference(ref_x, cu)
                expected.backward(dy)
                assert x.grad is not None and ref_x.grad is not None
                assert torch.equal(out, expected) and torch.equal(x.grad, ref_x.grad)
                x.grad = None
                for p, ref in zip(
                    model.parameters(), reference.parameters(), strict=True
                ):
                    assert p.grad is not None and p.grad.dtype == torch.float32
                    grad = (
                        p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                    )
                    assert ref.grad is not None and torch.equal(grad, ref.grad)
                opt.step()
                opt.zero_grad()
                reference.zero_grad()
                opt.synchronize_offload()
                for p, ref in zip(
                    model.parameters(), reference.parameters(), strict=True
                ):
                    master = opt.state[p]["master"]
                    if fsdp == 2:
                        assert local(master).is_pinned()
                    ref.detach().copy_(master.to(device).full_tensor())
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_mxfp8_sharded_training(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)


@pytest.mark.filterwarnings(
    r"ignore:torch\.distributed is disabled, .* in a single process:UserWarning:torch\.distributed\.checkpoint\."
)
def test_mxfp8_masters_survive_warmup_and_checkpoint(tmp_path: Path) -> None:
    device = torch.device("cpu")
    torch.manual_seed(12)
    model = _Projections(device)
    initial = {name: p.detach().float() for name, p in model.named_parameters()}
    _, opt = training_optimizer(model, device, 0.01)
    assert isinstance(opt, AdamW)
    state = TrainingState(model, opt)

    def check(expected: dict[str, torch.Tensor]) -> None:
        checkpoint = state.state_dict()["model"]
        assert checkpoint.keys() == expected.keys()
        for name, p in model.named_parameters():
            assert isinstance(p, BlockScaledTensor) and p.grad_dtype == torch.float32
            assert p.storage_bytes == p.numel() + p.numel() // 1024
            assert torch.equal(expected[name], checkpoint[name])
            packed = _pack(expected[name])
            assert torch.equal(
                p.blocks.view(torch.uint8), packed.blocks.view(torch.uint8)
            )
            assert torch.equal(p.scales, packed.scales)

    check(initial)
    dcp.save({"train": state}, checkpoint_id=tmp_path / "fresh")
    with temporary_update(model, opt) as scratch:
        for p in model.parameters():
            p.grad = torch.randn(p.shape)
        scratch.step()
    assert not opt.state
    check(initial)
    model.proj.weight.grad = torch.randn(model.proj.weight.shape)
    opt.step()
    updated = initial.copy()
    updated["proj.weight"] = opt.state[model.proj.weight]["master"].clone()
    assert not torch.equal(initial["proj.weight"], updated["proj.weight"])
    check(updated)
    dcp.save({"train": state}, checkpoint_id=tmp_path / "partial")
    dcp.load({"train": state}, checkpoint_id=tmp_path / "fresh")
    check(initial)
    assert not opt.state
    weights = state.model_state_dict()
    dcp.load({"train": weights}, checkpoint_id=tmp_path / "partial")
    state.load_state_dict(weights)
    check(updated)
    assert not opt.state
    dcp.load({"train": state}, checkpoint_id=tmp_path / "partial")
    check(updated)
    assert list(opt.state) == [model.proj.weight]

    # A reset clears moments while preserving the exact FP32 weights.
    master = opt.state[model.proj.weight]["master"]
    opt.state.clear()
    assert state.model_state_dict()["model"]["proj.weight"] is master
    check(updated)
    model.proj.weight.grad = torch.zeros(model.proj.weight.shape)
    opt.step()
    assert opt.state[model.proj.weight]["master"] is master
