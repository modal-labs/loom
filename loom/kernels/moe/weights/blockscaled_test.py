"""Forward formats and adjoints for frozen block-scaled expert banks."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers import MoEActivation, MoEWorkspace, build_moe_plan, run_moe
from loom.models.moe import ExpertBank
from loom.numerics import DType

from .._testing import reference_moe


def test_activation_format_requires_weight_format() -> None:
    with pytest.raises(ValueError, match="activation_format requires weight_format"):
        build_moe_plan("cpu", activation_format=DType.MXFP8)


@pytest.mark.parametrize(
    "weight,invalid", [(DType.MXFP4, DType.NVFP4), (DType.NVFP4, DType.MXFP8)]
)
def test_fp4_activation_formats(weight: DType, invalid: DType) -> None:
    plan = build_moe_plan("cpu", weight_format=weight)
    assert plan.activation_format == plan.weight_format == weight
    with pytest.raises(ValueError, match=f"do not support {invalid}"):
        build_moe_plan("cpu", weight_format=weight, activation_format=invalid)
    with torch.device("meta"):
        assert ExpertBank(128, 128, 2, weight_format=weight).activation_format == weight
        with pytest.raises(ValueError, match=f"do not support {invalid}"):
            ExpertBank(128, 128, 2, weight_format=weight, activation_format=invalid)


@pytest.mark.parametrize("fmt", [DType.MXFP4, DType.MXFP8, DType.NVFP4])
def test_packed_graph_stages_fresh_gather_before_backward(fmt: DType) -> None:
    from loom.layers.moe_graph_weights import ExpertStaging, ExpertWeights

    bank = ExpertBank(64, 32, 2, weight_format=fmt, zero=True)
    bank.forward_dtype = DType.BF16
    resident = ExpertWeights(*bank.operands(), None, None)
    captured = resident.for_capture()
    assert captured.matches(resident)
    assert not captured.parameters()

    bank.prepare_for_fsdp()
    gathered = ExpertWeights(*bank.operands(), None, None)
    staging = ExpertStaging(gathered)
    staged = staging.weights.gate_up
    assert isinstance(staged, BlockScaledTensor)
    assert not captured.matches(staging.weights)
    reload = staging.stage(gathered)

    # FSDP replaces the parameter. Replay must update the original graph buffers.
    replacement = BlockScaledTensor.expert_weight(fmt, 2, 64, 64)
    assert isinstance(replacement, BlockScaledTensor)
    for part in replacement.parts:
        part.view(torch.uint8).fill_(1)
    bank.gate_up_proj = replacement
    reload()
    for dst, src in zip(staged.parts, replacement.parts, strict=True):
        assert torch.equal(dst.view(torch.uint8), src.view(torch.uint8))


def _bank(hidden: int = 256, intermediate: int = 512) -> ExpertBank:
    bank = ExpertBank(
        hidden,
        intermediate,
        4,
        weight_format=DType.MXFP4,
        activation=MoEActivation.CLAMPED_RELU2,
        activation_format=DType.MXFP8,
    )
    for weight in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(weight, BlockScaledTensor)
        weight.blocks.random_(0, 256)
        weight.scales.random_(119, 123)
    return bank


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp4_experts_with_mxfp8_inputs() -> None:
    torch.manual_seed(942)
    with torch.device("cuda"):
        bank = _bank()
        x = torch.randn(139, 256, dtype=torch.bfloat16)
        ids = torch.arange(2 * len(x)).view(-1, 2) % 4
        scores = torch.rand(ids.shape)
    y = bank(x, ids, scores)
    assert torch.equal(y[:13], bank(x[:13], ids[:13], scores[:13]))
    w4a4 = build_moe_plan(
        x.device, weight_format=DType.MXFP4, activation=bank.activation
    )
    with pytest.raises(ValueError, match="MoE plan expects"):
        run_moe(w4a4, x, ids, scores, *bank.operands())
    # A4 inputs have appreciably more error than A8 at these scales.
    weights = []
    for w in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(w, BlockScaledTensor)
        weights.append(w.dequantize())
    plan = build_moe_plan(x.device, backend="torch", activation=bank.activation)
    reference = run_moe(plan, x, ids, scores, *weights)
    assert (y.float() - reference.float()).norm() < 0.09 * reference.float().norm()


def _ep_worker(rank: int, store: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    group = dist.group.WORLD
    assert group is not None
    torch.manual_seed(513 + rank)
    with device:
        # Like GPT-OSS, both projections need a partial final W4A8 tile.
        bank = _bank(320, 448)
        x = torch.randn(149 - 12 * rank, 320, dtype=torch.bfloat16, requires_grad=True)
        rows = torch.arange(len(x))
        ids = torch.stack((rows % 4, 4 + rows % 2), -1)
        scores = torch.rand(ids.shape, requires_grad=True)
    local = build_moe_plan(device, activation=bank.activation)
    workspace = MoEWorkspace(
        tokens_per_rank=149, topk=2, hidden=320, experts_per_rank=4
    )
    peer = build_moe_plan(
        device,
        group=group,
        weight_format=DType.MXFP4,
        activation_format=DType.MXFP8,
        activation=bank.activation,
        peer=workspace,
    )
    try:
        args = (x, ids, scores, *bank.operands())
        expected = reference_moe(local, *args, group=group)
        actual = run_moe(peer, *args)
        assert torch.equal(actual, expected)
        dy = torch.randn_like(x)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (x, scores), dy),
            torch.autograd.grad(expected, (x, scores), dy),
            rtol=0,
            atol=0,
        )
    finally:
        peer.close()
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_mxfp4_peer_matches_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_ep_worker, args=(peer_store,), nprocs=2)
