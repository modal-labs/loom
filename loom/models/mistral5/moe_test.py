"""Shortcut routing, packed expert math, and native expert-parallel projections."""

from __future__ import annotations

from typing import Literal

import pytest
import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.mxfp4_reference import decode_weight
from loom.layers import MoEWorkspace, build_moe_plan, run_moe
from loom.layers.linear import LoRALinear
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from ..moe import LayerRouting
from .checkpoint import Mistral5Config
from .moe import DenseMLP, Experts, ShortcutMoE


def _initialize(bank: Experts) -> None:
    for weight in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(weight, BlockScaledTensor)
        weight.blocks.random_(0, 256)
        weight.scales.random_(119, 123)


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_shortcut_moe(bias_space: Literal["logit", "score"]) -> None:
    torch.manual_seed(421)
    c = Mistral5Config(
        hidden_size=48,
        expert_hidden_dim=64,
        expert_latent_dim=32,
        num_experts=4,
        num_experts_per_token=2,
        router_bias_space=bias_space,
    )
    layer = ShortcutMoE(c).requires_grad_(False)
    layer.gate.weight.normal_(std=0.1)
    layer.router_biases.copy_(torch.tensor([0.3, -0.2, 0.1, 0.0]))
    _initialize(layer.experts)
    parts = layer.experts.checkpoint_parts("experts", "weight", "weight_scale")
    assert len(parts) == c.num_experts * 4
    assert parts["experts.0.w1.weight"].shape == (64, 16)
    assert parts["experts.0.w2.weight_scale"].shape == (32, 2)

    x, shortcut = (
        torch.randn(2, 5, c.hidden_size, requires_grad=True) for _ in range(2)
    )
    routes = LayerRouting()
    routed, dense = layer(x, shortcut, routes)
    y = routed + dense
    logits = F.linear(shortcut, layer.gate.weight)
    p = logits.sigmoid()
    keys = logits if bias_space == "logit" else p
    ids = (keys + layer.router_biases).topk(2, sorted=False).indices
    assert routes.experts is not None
    assert torch.equal(routes.experts[1], ids.flatten(0, 1))
    scores = p.gather(-1, ids)
    scores = c.routed_scale * scores / scores.sum(-1, keepdim=True)

    def projection(name: str) -> Tensor:
        codes, scales = (
            torch.stack(
                [parts[f"experts.{expert}.{name}.{suffix}"] for expert in range(4)]
            )
            for suffix in ("weight", "weight_scale")
        )
        return decode_weight(codes.unflatten(-1, (-1, 16)), scales).float()

    latent = layer.routed_expert_down_proj(shortcut)
    pre = torch.einsum("bsh,bskih->bski", latent, projection("w1")[ids])
    act = (16 * torch.tanh(pre / 16)).relu().square()
    mixture = torch.einsum("bsk,bskhi,bski->bsh", scores, projection("w2")[ids], act)
    shared = layer.shared_experts
    target = shared.w2((16 * torch.tanh(shared.w1(x) / 16)).relu().square())
    target = target + layer.routed_expert_up_proj(layer.routed_expert_norm(mixture))
    torch.testing.assert_close(y, target)
    dy = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, (x, shortcut), dy),
        torch.autograd.grad(target, (x, shortcut), dy),
    )


def _bank(device: torch.device) -> Experts:
    with device:
        bank = Experts(256, 512, 4, None, activation=MoEActivation.CLAMPED_RELU2)
    _initialize(bank)
    return bank


@pytest.mark.gpu(sm=(100, 103))
def test_dense_down_adapter_replays_clamped_relu2() -> None:
    torch.manual_seed(314)
    mlp = DenseMLP(128, 512).cuda().bfloat16().requires_grad_(False)
    down = LoRALinear(mlp.w2, rank=16)
    torch.nn.init.normal_(down.lora_B.weight, std=0.02)
    mlp.set_submodule("w2", down)
    x = torch.randn(133, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (x, down.lora_A.weight, down.lora_B.weight)
    target = down((16 * torch.tanh(mlp.w1(x).float() / 16)).relu().square().bfloat16())
    grads = torch.autograd.grad(target, leaves, dy)
    for dtype, tolerance in ((DType.BF16, 0.015), (DType.MXFP8, 0.075)):
        mlp.save_preactivation = dtype
        saved = []

        def pack(tensor: Tensor) -> Tensor:
            if tensor.shape == (133, 512):
                saved.append(tensor.dtype)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = mlp(x)
        assert saved == [torch.bfloat16 if dtype == DType.BF16 else torch.float8_e4m3fn]
        assert (y - target).float().norm() < 0.01 * target.float().norm()
        for got, want in zip(torch.autograd.grad(y, leaves, dy), grads, strict=True):
            assert (got - want).float().norm() < tolerance * want.float().norm()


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
        _check_peer(device, rank)
    finally:
        dist.destroy_process_group()


def _check_peer(device: torch.device, rank: int) -> None:
    from loom.kernels.moe._testing import reference_moe

    group = dist.group.WORLD
    assert group is not None
    torch.manual_seed(513 + rank)
    bank = _bank(device)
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
