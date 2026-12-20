"""Forward formats and adjoints for frozen block-scaled expert banks."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from loom.block_scaled_tensor import BlockScaledTensor
from loom.layers import MoEActivation, MoEWorkspace, build_moe_plan, run_moe
from loom.models.fp4 import MXFP4ExpertBank, NVFP4ExpertBank
from loom.numerics import DType

from .._testing import reference_moe
from .mxfp4_decode import decode_weight


def test_fp4_activation_formats() -> None:
    with torch.device("meta"):
        assert MXFP4ExpertBank(128, 128, 2, None).activation_format == DType.MXFP4
        assert NVFP4ExpertBank(128, 128, 2, None).activation_format == DType.NVFP4
        with pytest.raises(ValueError, match="do not support mxfp8"):
            NVFP4ExpertBank(128, 128, 2, None, activation_format=DType.MXFP8)
        with pytest.raises(ValueError, match="do not support nvfp4"):
            MXFP4ExpertBank(128, 128, 2, None, activation_format=DType.NVFP4)


def _bank() -> MXFP4ExpertBank:
    bank = MXFP4ExpertBank(
        256,
        512,
        4,
        None,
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
    # A4 inputs have appreciably more error than A8 at these scales.
    weights = []
    for w in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(w, BlockScaledTensor)
        weights.append(decode_weight(w.blocks, w.scales))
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
        bank = _bank()
        x = torch.randn(149 - 12 * rank, 256, dtype=torch.bfloat16, requires_grad=True)
        rows = torch.arange(len(x))
        ids = torch.stack((rows % 4, 4 + rows % 2), -1)
        scores = torch.rand(ids.shape, requires_grad=True)
    local = build_moe_plan(device, activation=bank.activation)
    workspace = MoEWorkspace(
        tokens_per_rank=149,
        topk=2,
        hidden=256,
        experts_per_rank=4,
        compute=DType.MXFP4,
        lora_rank=16,
    )
    peer = build_moe_plan(
        device, group=group, activation=bank.activation, peer=workspace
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
        # Exercise a non-aligned rank and a narrower source projection than SwiGLU.
        bank.attach_lora((13,))
        adapter = bank.expert_lora
        assert adapter is not None
        torch.nn.init.normal_(adapter.up_B, std=0.1)
        torch.nn.init.normal_(adapter.down_A, std=0.05)
        torch.nn.init.normal_(adapter.down_B, std=0.1)
        for shared in (adapter.up_A, adapter.down_B):
            dist.broadcast(shared.detach(), src=0)
        factors, _ = adapter.routed_factors(ids, None)
        assert factors is not None
        expected = reference_moe(local, *args, group=group, lora=factors)
        actual = run_moe(peer, *args, lora=factors)
        assert torch.equal(actual, expected)
        leaves = (x, scores, *factors)
        got = torch.autograd.grad(actual, leaves, dy)
        want = torch.autograd.grad(expected, leaves, dy)
        # The reference computes shared projections at the destination.
        for grads in (got, want):
            for g in (grads[2], grads[-1]):
                dist.all_reduce(g)
        for g, ref in zip(got, want, strict=True):
            error = (g.float() - ref.float()).norm() / ref.float().norm().clamp_min(
                1e-12
            )
            assert error < 0.01
    finally:
        peer.close()
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_mxfp4_peer_matches_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_ep_worker, args=(peer_store,), nprocs=2)
