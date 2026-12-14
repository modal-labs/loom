"""Ungated routed experts: adapter slots, numerics, checkpointing and EP parity."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from loom._testing import run_cpu_workers
from loom.adapters import AdapterSlot, set_adapter_layout
from loom.checkpoint import load_adapter, save_adapter
from loom.engine import Microbatch, PackedDocuments, train_step
from loom.layers.lora_config import LoRAConfig
from loom.parallelism import Parallelism, expert_shards
from loom.parameter_policy import configure_parameter_numerics
from loom.train import (
    ActivationCheckpointing,
    TrainingConfig,
    prepare_model,
    training_optimizer,
)

from .checkpoint import Nemotron3Config
from .model import Nemotron3
from .moe import MoE

_TOP_K = 3


def _model(
    latent: int | None,
    ranks: tuple[int, ...],
    device: torch.device | str = "cpu",
    *,
    pinned: tuple[int, ...] = (),
) -> Nemotron3:
    """Two MoE blocks around a dense MLP. Routing needs no sequence mixer."""
    torch.manual_seed(613)
    device = torch.device(device)
    c = Nemotron3Config(
        layers_block_type=("moe", "mlp", "moe"),
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        mamba_num_heads=4,
        vocab_size=64,
        n_routed_experts=8,
        num_experts_per_tok=_TOP_K,
        moe_intermediate_size=96,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=latent,
        routed_scaling_factor=2.5,
    )
    previous = torch.get_default_dtype()
    # Like the loader, keep the explicitly FP32 router bias out of the cast.
    torch.set_default_dtype(torch.bfloat16 if device.type == "cuda" else previous)
    try:
        model = Nemotron3(c).requires_grad_(False)
    finally:
        torch.set_default_dtype(previous)
    model.attach_adapters(tuple(LoRAConfig(r, train_attn=False) for r in ranks))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad or ".experts." in name or ".gate.weight" in name:
                p.normal_(0.0, 0.06)
        for module in model.modules():
            if isinstance(module, MoE) and pinned:
                # A dominant selection bias fixes the routes. BF16 roundoff near
                # a top-k tie would otherwise move gradients between experts.
                module.gate.e_score_correction_bias[list(pinned)] = 8.0
    return model.to(device)


def _experts(model: Nemotron3) -> list[MoE]:
    return [m for m in model.modules() if isinstance(m, MoE)]


def _uses_peer(model: Nemotron3) -> bool:
    plan = model.expert_banks()[0].moe_plan
    assert plan is not None
    return plan.uses_peer


def test_dynamic_slot_initializes_and_restores_ungated_factors(tmp_path: Path) -> None:
    model = _model(16, (4, 4))
    model.max_lora_rank = 4
    set_adapter_layout(model, (None, None))
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    slot = AdapterSlot(model, 1)
    slot.initialize(LoRAConfig(3, train_attn=False), optimizer, seed=5)
    factors = _experts(model)[0].experts.expert_lora
    assert factors is not None
    bank = factors.adapter_for_slot(1)
    assert bank.rank == 3 and bank.factor_names == ("up_A", "up_B", "down_A", "down_B")
    assert not hasattr(bank, "gate_A")
    # Only the active rank is drawn. Both B factors start at zero.
    assert bank.up_A[:3].abs().sum(1).gt(0).all() and not bank.up_A[3:].any()
    assert bank.down_A[:, :3].any() and not bank.down_A[:, 3:].any()
    assert not bank.up_B.any() and not bank.down_B.any()
    with torch.no_grad():
        bank.up_B.normal_()
        bank.down_B.normal_()
    saved = {name: bank._factor(name).clone() for name in bank.factor_names}

    destination = tmp_path / "adapter"
    save_adapter(model, destination, base_model_name_or_path="tiny", adapter_slot=1)
    path = destination / "loom_adapter_config.json"
    metadata = json.loads(path.read_text())
    assert metadata["format"] == "loom.expert_lora.ungated.v1"
    assert set(metadata["expert_axis"]) == {"up_proj", "down_proj"}
    slot.reset(None, optimizer)
    assert not any(getattr(bank, name).any() for name in bank.factor_names)
    load_adapter(model, destination, base_model_name_or_path="tiny", adapter_slot=1)
    assert bank.rank == 3
    for name, value in saved.items():
        torch.testing.assert_close(bank._factor(name), value)

    # A gated bank's format must never be accepted for these two projections.
    path.write_text(json.dumps(metadata | {"format": "loom.expert_lora.v1"}))
    slot.reset(None, optimizer)
    with pytest.raises(ValueError, match="Incompatible adapter format"):
        load_adapter(model, destination, base_model_name_or_path="tiny", adapter_slot=1)


def test_parameter_policy_names_ungated_factors() -> None:
    model = _model(None, (2, 3))
    policies = configure_parameter_numerics(model)
    assert len(policies) == len(list(model.parameters()))
    assert not any("expert_lora" in name or "gate_proj" in name for name in policies)
    bank = "backbone.layers.0.mixer.experts."
    for adapter in ("", "extra_adapters.0."):
        for projection in ("up_proj", "down_proj"):
            for factor in ("lora_A", "lora_B"):
                assert f"{bank}{adapter}{projection}.{factor}.weight" in policies


def _batch(lengths: tuple[int, ...], mixed: bool, device: torch.device) -> Microbatch:
    ids = 1 + torch.arange(sum(lengths), device=device) % 63
    return Microbatch(
        ids[None],
        packed=PackedDocuments.from_lengths(lengths, device),
        adapter_slots=torch.tensor([0, 1], device=device) if mixed else None,
    )


def _step(
    model: Nemotron3, *batches: Microbatch, group: dist.ProcessGroup | None = None
) -> tuple[float, float]:
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    result = train_step(model, optimizer, list(batches), context_group=group)
    return result.loss, result.grad_norm


def _gradient_error(model: Nemotron3, reference: Nemotron3) -> float:
    got, want = [], []
    for name, p in model.named_parameters():
        grad = reference.get_parameter(name).grad
        if p.requires_grad:
            assert p.grad is not None and grad is not None, name
            got.append(p.grad.flatten())
            want.append(grad.flatten())
    return ((torch.cat(got) - torch.cat(want)).norm() / torch.cat(want).norm()).item()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("latent", [None, 32])
@pytest.mark.parametrize("mixed", [False, True])
def test_preactivation_policies_match_plain_autograd(
    device: str, latent: int | None, mixed: bool
) -> None:
    ranks = (2, 3) if mixed else (2,)
    reference = _model(latent, ranks, device)
    batch = _batch((7, 13), mixed, torch.device(device))
    reference.configure_training(TrainingConfig(activation_checkpointing=None))
    expected = _step(reference, batch)
    # E4M3 saves round each rectified preactivation to three mantissa bits.
    lossy = device == "cuda" and torch.cuda.get_device_capability()[0] >= 9
    for policy in (ActivationCheckpointing.PREACT_MXFP8, ActivationCheckpointing.LAYER):
        model = _model(latent, ranks, device)
        model.configure_training(TrainingConfig(activation_checkpointing=policy))
        # Only latent experts replay from their narrow per-token input.
        replays = policy.preactivation is not None and latent is not None
        assert all(block.recompute_experts == replays for block in _experts(model))
        loss, _ = _step(model, batch)
        assert loss == pytest.approx(expected[0], rel=1e-5)
        tolerance = 0.065 if lossy and policy.preactivation else 1e-5
        assert _gradient_error(model, reference) < tolerance


@pytest.mark.parametrize("latent", [None, 16])
def test_latent_experts_keep_no_per_route_activations(latent: int | None) -> None:
    model = _model(latent, (2,))
    model.configure_training(TrainingConfig())
    tokens = 20
    ids = torch.arange(tokens)[None] % 64
    saved: list[torch.Size] = []

    def record(value: Tensor) -> Tensor:
        saved.append(value.shape)
        return value

    with torch.autograd.graph.saved_tensors_hooks(record, lambda value: value):
        model(ids).sum().backward()
    per_route = [shape for shape in saved if shape and shape[0] == tokens * _TOP_K]
    assert bool(per_route) == (latent is None)


def _compare_ep(rank: int, path: str, backend: str) -> None:
    torch.set_num_threads(1)
    cuda = backend == "peer"
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if cuda else "gloo", init_method=path, rank=rank, world_size=2
    )
    try:
        lengths = (61, 99) if cuda else (7, 13)
        # On GPU, route two home experts on rank 0 and one on rank 1, so rank 1
        # also executes replicas.
        pinned = (0, 1, 6) if cuda else ()
        mesh = Parallelism(num_gpus=2, cp=2, ep=2)
        group = mesh.create_context_group()
        worst = torch.zeros((), device=device)
        for latent, mixed, policy in (
            (32, True, ActivationCheckpointing.PREACT_MXFP8),
            (32, False, ActivationCheckpointing.LAYER),
            (None, False, ActivationCheckpointing.PREACT_MXFP8),
            (None, True, ActivationCheckpointing.LAYER),
        ):
            ranks = (2, 3) if mixed else (2,)
            serial = _model(latent, ranks, device, pinned=pinned)
            local = deepcopy(serial)
            serial.configure_training(TrainingConfig(activation_checkpointing=policy))
            local.configure_training(
                TrainingConfig(
                    parallelism=mesh,
                    activation_checkpointing=policy,
                    ep_backend=backend,
                )
            )
            # Zigzag shards pad each odd document by one token.
            capacity = sum(lengths) // 2 + len(lengths)
            mesh.configure_experts(
                local, backend=backend, tokens_per_rank=capacity if cuda else None
            )
            assert _uses_peer(local) == cuda
            batch = _batch(lengths, mixed, device)
            expected = _step(serial, batch)
            actual = _step(local, batch, group=group)
            assert actual[0] == pytest.approx(expected[0], rel=2e-3 if cuda else 5e-5)
            assert actual[1] == pytest.approx(expected[1], rel=2e-2 if cuda else 5e-5)
            sharded = expert_shards(local)
            for name, p in local.named_parameters():
                if not p.requires_grad:
                    continue
                grad = serial.get_parameter(name).grad
                assert p.grad is not None and grad is not None, name
                if p in sharded:
                    grad = grad.chunk(2)[rank]
                if cuda:
                    error = (p.grad - grad).norm() / grad.norm().clamp_min(1e-12)
                    worst = torch.maximum(worst, error)
                    assert error < 0.03, (latent, mixed, policy, name, error.item())
                else:
                    torch.testing.assert_close(
                        p.grad, grad, rtol=5e-5, atol=2e-6, msg=name
                    )
            local.close_expert_parallel()
        if cuda and rank == 0:
            print(f"peer/serial worst gradient relative L2={worst.item():.4g}")
    finally:
        dist.destroy_process_group()


def test_cp_and_all_to_all_ep_match_serial(tmp_path: Path) -> None:
    run_cpu_workers(_compare_ep, (tmp_path / "dist").as_uri(), "torch")


@pytest.mark.gpu(count=2, sm_min=90)
def test_cp_and_peer_ep_match_serial(peer_store: str) -> None:
    mp.spawn(_compare_ep, args=(f"file://{peer_store}", "peer"), nprocs=2)


def _compare_efsdp(rank: int, path: str, cuda: bool) -> None:
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    mesh = Parallelism(num_gpus=4, cp=2, ep=2, fsdp=4)
    dist.init_process_group(
        "nccl" if cuda else "gloo", init_method=path, rank=rank, world_size=4
    )
    try:
        group = mesh.create_context_group()
        # On GPU the default transport is peer and frozen banks are reloaded.
        options = (
            TrainingConfig(microbatch_tokens=512)
            if cuda
            else TrainingConfig(ep_backend="torch")
        )
        pairs = ((61, 99), (83, 41)) if cuda else ((7, 13), (11, 5))
        # One adapter leaves its per-expert factors to E-FSDP. Mixed adapters
        # keep every trainable factor on its EP owner.
        for mixed in (False, True):
            ranks = (2, 3) if mixed else (2,)
            serial = _model(32, ranks, device, pinned=(0, 1, 6) if cuda else ())
            local = deepcopy(serial)
            serial.configure_training(options)
            prepare_model(local, replace(options, parallelism=mesh))
            runner, optimizer = training_optimizer(
                local, device, 1e-4, parallelism=mesh
            )
            # The replay in backward calls a bank that FSDP has already gathered.
            assert all(isinstance(bank, FSDPModule) for bank in local.expert_banks())
            assert all(block.recompute_experts for block in _experts(local))
            # Each CP pair trains its own microbatch.
            batches = [_batch(lengths, mixed, device) for lengths in pairs]
            expected = _step(serial, *batches)
            actual = train_step(
                runner, optimizer, [batches[rank // mesh.cp]], context_group=group
            )
            assert _uses_peer(local) == cuda
            assert actual.loss == pytest.approx(expected[0], rel=2e-3 if cuda else 5e-5)
            sharded = expert_shards(local)
            managed = 0
            for name, p in local.named_parameters():
                if not p.requires_grad:
                    continue
                grad, got = serial.get_parameter(name).grad, p.grad
                assert got is not None and grad is not None, name
                if isinstance(got, DTensor):
                    managed += p in sharded
                    got = got.full_tensor()
                if p in sharded:
                    grad = grad.chunk(mesh.ep)[rank % mesh.ep]
                if cuda:
                    error = (got - grad).norm() / grad.norm().clamp_min(1e-12)
                    assert error < 0.03, (mixed, name, error.item())
                else:
                    torch.testing.assert_close(
                        got, grad, rtol=5e-5, atol=2e-6, msg=name
                    )
            assert bool(managed) != mixed
            local.close_expert_parallel()
    finally:
        dist.destroy_process_group()


def test_latent_replay_matches_serial_under_expert_fsdp(tmp_path: Path) -> None:
    run_cpu_workers(_compare_efsdp, (tmp_path / "dist").as_uri(), False, nprocs=4)


@pytest.mark.gpu(count=4, sm_min=90)
def test_peer_latent_replay_matches_serial_under_expert_fsdp(peer_store: str) -> None:
    mp.spawn(_compare_efsdp, args=(f"file://{peer_store}", True), nprocs=4)
