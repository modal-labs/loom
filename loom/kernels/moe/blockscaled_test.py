"""Forward formats and adjoints for frozen block-scaled expert banks."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.mxfp4_reference import decode_weight
from loom.layers import MoEActivation, MoEWorkspace, build_moe_plan, run_moe
from loom.models.fp4 import MXFP4ExpertBank, NVFP4ExpertBank
from loom.numerics import DType


def test_fp4_activation_formats() -> None:
    with torch.device("meta"):
        assert MXFP4ExpertBank(128, 128, 2, None).activation_format == DType.MXFP4
        assert NVFP4ExpertBank(128, 128, 2, None).activation_format == DType.NVFP4
        mixed = MXFP4ExpertBank(128, 128, 2, None, activation_format=DType.MXFP8)
        assert mixed.activation_format == DType.MXFP8
        with pytest.raises(
            ValueError, match="nvfp4 expert weights do not support mxfp8"
        ):
            NVFP4ExpertBank(128, 128, 2, None, activation_format=DType.MXFP8)
        with pytest.raises(
            ValueError, match="mxfp4 expert weights do not support nvfp4"
        ):
            MXFP4ExpertBank(128, 128, 2, None, activation_format=DType.NVFP4)


def _bank(
    device: torch.device, activation_format: DType = DType.MXFP8
) -> MXFP4ExpertBank:
    with device:
        bank = MXFP4ExpertBank(
            256,
            512,
            4,
            None,
            activation=MoEActivation.CLAMPED_RELU2,
            activation_format=activation_format,
        )
    for weight in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(weight, BlockScaledTensor)
        weight.blocks.random_(0, 256)
        weight.scales.random_(119, 123)
    return bank


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp4_experts_with_mxfp8_inputs() -> None:
    torch.manual_seed(942)
    device = torch.device("cuda")
    bank = _bank(device)
    x = torch.randn(139, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(len(x) * 2, device=device).view(-1, 2) % 4
    scores = torch.rand(ids.shape, device=device, requires_grad=True)
    up, down = bank.operands()
    assert up.activation_format == down.activation_format == DType.MXFP8
    dy = torch.randn_like(x)

    def evaluate(save: DType | None) -> tuple[Tensor, ...]:
        plan = build_moe_plan(
            device, activation=bank.activation, save_preactivation=save
        )
        y = run_moe(plan, x, ids, scores, up, down)
        return y.detach(), *torch.autograd.grad(y, (x, scores), dy)

    y, dx, ds = evaluate(None)
    y8, dx8, ds8 = evaluate(DType.MXFP8)
    assert torch.equal(y, y8) and torch.equal(ds, ds8)
    assert (dx8.float() - dx.float()).norm() < 0.075 * dx.float().norm()
    torch.testing.assert_close(evaluate(DType.MXFP8), (y8, dx8, ds8), atol=0, rtol=0)
    # Reordering other routes or removing them must leave each token unchanged.
    assert torch.equal(y[:13], bank(x[:13], ids[:13], scores[:13]))
    # A4 inputs have appreciably more error than A8 inputs at these scales.
    tensors = []
    for weight in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(weight, BlockScaledTensor)
        tensors.append(decode_weight(weight.blocks, weight.scales))
    reference = run_moe(
        build_moe_plan(
            device, backend="torch", activation=bank.activation, save_preactivation=None
        ),
        x,
        ids,
        scores,
        *tensors,
    )
    assert (y.float() - reference.float()).norm() < 0.09 * reference.float().norm()


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp4_adjoint_skips_empty_experts() -> None:
    torch.manual_seed(203)
    device = torch.device("cuda")
    cu = torch.tensor([0, 0, 34, 34, 35], device=device, dtype=torch.int32)
    for bank in _bank(device).operands():
        full = bank.materialize_adjoint()
        used = bank.materialize_adjoint(cu=cu)
        # The scale buffer starts at zero, even for skipped groups. Never
        # read the uninitialized FP8 codes for an expert with no rows.
        sf = used.scale.view(torch.uint8)
        assert torch.count_nonzero(sf[::2]) == 0
        assert torch.equal(sf[1::2], full.scale.view(torch.uint8)[1::2])
        assert torch.equal(
            used.qdata.view(torch.uint8)[1::2], full.qdata.view(torch.uint8)[1::2]
        )


def _ep_worker(rank: int, store: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=device
    )
    try:
        for fmt in (DType.MXFP4, DType.MXFP8):
            _check_peer(device, rank, fmt)
    finally:
        dist.destroy_process_group()


def _check_peer(device: torch.device, rank: int, fmt: DType) -> None:
    from loom.kernels.moe._testing import reference_moe

    group = dist.group.WORLD
    assert group is not None
    torch.manual_seed(513 + rank)
    bank = _bank(device, fmt)
    plan = build_moe_plan(
        device,
        group=group,
        activation=bank.activation,
        peer=MoEWorkspace(
            tokens_per_rank=149,
            topk=2,
            hidden=256,
            experts_per_rank=4,
            compute=DType.MXFP4,
        ),
    )
    try:
        local = build_moe_plan(device, activation=bank.activation)
        x = torch.randn(
            149 - 12 * rank,
            256,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        rows = torch.arange(len(x), device=device)
        ids = torch.stack((rows % 4, 4 + rows % 2), -1)
        scores = torch.rand(ids.shape, device=device, requires_grad=True)
        up, down = bank.operands()
        expected = reference_moe(local, x, ids, scores, up, down, group=group)
        dy = torch.randn_like(x)
        grads = torch.autograd.grad(expected, (x, scores), dy)
        # Force both the direct and deduplicated remote gradient reads.
        for threshold in (1 << 30, 0):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr("loom.kernels.moe.nvlink._MIN_STAGE_BYTES", threshold)
                actual = run_moe(plan, x, ids, scores, up, down)
                assert torch.equal(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, (x, scores), dy), grads, rtol=0, atol=0
                )
    finally:
        plan.close()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_mxfp4_peer_matches_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_ep_worker, args=(peer_store,), nprocs=2)
