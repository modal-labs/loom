from __future__ import annotations

import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from loom import (
    LoRAConfig,
    LoRASnapshot,
    Microbatch,
    Parallelism,
    Trainer,
    TrainingConfig,
)
from loom._sft import sft_step
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.adapters import scaled_factors
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers.linear import LoRALinear
from loom.optimizer import AdamW
from loom.train import batch_flop_count

A = torch.arange(9)[None] + 40
B = torch.arange(5)[None] + 120
# A larger epsilon keeps Adam from amplifying summation-order differences.
EPS = 1e-4


@reference_attention()
def test_adamw_settings_last_for_one_adapters_update() -> None:
    torch.manual_seed(41)
    serial = build_test_gpt_oss(lora_adapters=[LoRAConfig(4), LoRAConfig(3)])
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
    model = deepcopy(serial)
    adam = torch.optim.AdamW(serial.parameters(), lr=1e-3, eps=EPS)
    mixed = Microbatch(
        torch.cat((A, B), 1),
        packed=PackedDocuments.from_lengths((9, 5), "cpu"),
        adapter_slots=torch.tensor([0, 1]),
    )
    own = [((0.5, 0.9), 1e-3, 0.3), ((0.8, 0.95), EPS, 0.0)]
    with Trainer(model) as trainer:
        assert isinstance(trainer.optimizer, AdamW)
        for group in trainer.optimizer.param_groups:
            group["eps"] = EPS
        # The second round continues each adapter's own moments.
        for _ in range(2):
            trainer.forward_backward(mixed)
            for slot, row in ((0, A), (1, B)):
                betas, eps, decay = own[slot]
                trainer.optim_step(slot=slot, betas=betas, eps=eps, weight_decay=decay)
                adam.param_groups[0].update(betas=betas, eps=eps, weight_decay=decay)
                adam.zero_grad(set_to_none=True)
                logits = serial(row, adapter_slots=torch.full_like(row, slot))
                F.cross_entropy(logits[0, :-1], row[0, 1:]).backward()
                adam.step()
        for name, p in model.named_parameters():
            if p.requires_grad:
                ref = serial.get_parameter(name)
                torch.testing.assert_close(p, ref, atol=1e-6, rtol=1e-5, msg=name)
        (group,) = trainer.optimizer.param_groups
        assert (group["betas"], group["eps"]) == ((0.9, 0.999), EPS)
        assert group["weight_decay"] == 0.01

        trainer.forward_backward(mixed)
        for betas in ((0.9, 1.0), (0.9,)):
            with pytest.raises(ValueError, match="betas"):
                trainer.optim_step(betas=betas)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="positive"):
            trainer.optim_step(eps=0.0)
        with pytest.raises(ValueError, match="nonnegative"):
            trainer.optim_step(weight_decay=-1.0)
        assert trainer.optim_step().grad_norm > 0


@reference_attention()
def test_alpha_matches_a_scaled_forward_and_round_trips(tmp_path: Path) -> None:
    torch.manual_seed(43)
    serial = build_test_gpt_oss(lora_adapters=[LoRAConfig(4)])
    torch.manual_seed(43)
    model = build_test_gpt_oss(lora_adapters=[LoRAConfig(4, alpha=16)])
    model.base_model_name_or_path = "fixtures/base"
    outputs = [
        n for n, p in serial.named_parameters() if n.endswith(("_B", "_B.weight"))
    ]
    # Live down_B is already random and scaled at initialization.
    assert any(
        n.endswith(".down_B") and serial.get_parameter(n).count_nonzero()
        for n in outputs
    )
    for name in outputs:
        torch.testing.assert_close(
            model.get_parameter(name), 4 * serial.get_parameter(name), atol=0, rtol=0
        )
    leaves = [p for p in serial.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(leaves, lr=1e-3, eps=EPS, weight_decay=0.3)
    with Trainer(model) as trainer:
        for group in trainer.optimizer.param_groups:
            group.update(eps=EPS, weight_decay=0.3)
        for clip in (0.05, None):
            if clip is None:
                metrics = sft_step(trainer, [Microbatch(A)])
            else:
                trainer.forward_backward(Microbatch(A))
                metrics = trainer.optim_step(max_grad_norm=clip)
            adam.zero_grad(set_to_none=True)
            scaled = {name: 4 * serial.get_parameter(name) for name in outputs}
            logits = torch.func.functional_call(serial, scaled, (A,))
            F.cross_entropy(logits[0, :-1], A[0, 1:]).backward()
            norm = torch.nn.utils.clip_grad_norm_(leaves, clip or float("inf"))
            adam.step()
            assert metrics.grad_norm == pytest.approx(norm.item(), rel=1e-5)

        def compare() -> None:
            for name, p in model.named_parameters():
                if p.requires_grad:
                    ref = serial.get_parameter(name) * (4 if name in outputs else 1)
                    torch.testing.assert_close(p, ref, atol=1e-6, rtol=1e-5, msg=name)

        compare()
        assert len(outputs) > 1 and norm > 0.05
        (group,) = trainer.optimizer.param_groups
        assert (group["lr"], group["weight_decay"]) == (1e-3, 0.3)

        # Files hold PEFT's B and alpha. A power-of-two scale reloads exactly.
        live = {name: p.detach().clone() for name, p in model.named_parameters()}
        trainer.save_adapter(tmp_path / "adapter", optimizer_state=True)
        config = json.loads((tmp_path / "adapter/loom_adapter_config.json").read_text())
        assert (config["r"], config["lora_alpha"]) == (4, 16)
        saved = load_file(tmp_path / "adapter/loom_adapter.safetensors")
        for key, param in (
            ("lm_head.lora_B.weight", "lm_head.lora_B.weight"),
            (
                "model.layers.0.mlp.experts.down_proj.lora_B.weight",
                "model.layers.0.mlp.experts.expert_lora.down_B",
            ),
        ):
            torch.testing.assert_close(saved[key], live[param] / 4, atol=0, rtol=0)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        trainer.load_adapter(tmp_path / "adapter", optimizer_state=True)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p, live[name], atol=0, rtol=0, msg=name)


def test_mixed_alphas_scale_each_expert_and_dense_factor_once() -> None:
    model = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(4, alpha=16), LoRAConfig(3, alpha=1.5)]
    )
    expected = {
        p: 0.5 if ".extra_adapters.0." in name else 4.0
        for name, p in model.named_parameters()
        if name.endswith(("_B", "_B.weight"))
    }
    assert set(expected.values()) == {0.5, 4.0}
    assert scaled_factors(model) == expected


def test_add_adapter_scales_random_down_b() -> None:
    model = build_test_gpt_oss(max_lora_rank=6, num_adapters=2)
    with Trainer(model) as trainer:
        trainer.add_adapter(LoRAConfig(4, alpha=4), slot=0, seed=7)
        trainer.add_adapter(LoRAConfig(4, alpha=16), slot=1, seed=7)
    bank = model.expert_banks()[0].expert_lora
    assert bank is not None
    plain, scaled = bank.adapter_for_slot(0), bank.adapter_for_slot(1)
    assert not scaled.down_A.any() and not scaled.down_B[:, 4:].any()
    assert plain.down_B[:, :4].count_nonzero()
    torch.testing.assert_close(scaled.down_B, 4 * plain.down_B, atol=0, rtol=0)


def test_reuse_preserves_other_adapter_and_rejects_bad_snapshot(tmp_path: Path) -> None:
    model = build_test_gpt_oss(max_lora_rank=7, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    leaves = tuple(model.parameters())
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    head = LoRAConfig(3, train_attn=False, train_mlp=False)
    with Trainer(model, lr=0.01) as training:
        with pytest.raises(ValueError, match="unloaded"):
            model(ids)
        with pytest.raises(ValueError, match="max_lora_rank"):
            training.add_adapter(LoRAConfig(8))
        training.add_adapter(LoRAConfig(7))
        training.add_adapter(head, slot=1, seed=1)
        sft_step(training, [Microbatch(ids, adapter_slots=torch.tensor([0, 1]))])
        state = training.optimizer.state
        other = model.get_parameter("lm_head.extra_adapters.0.lora_B.weight")
        assert len(state) > 2
        previous = other.detach().clone()
        moments = state[other]
        training.save_adapter(tmp_path / "head", slot=1)
        file = tmp_path / "head" / "adapter_model.safetensors"
        weights = load_file(file)
        assert {tuple(w.shape) for w in weights.values()} == {(3, 64), (512, 3)}
        training.remove_adapter()
        assert len(state) == 2
        assert all(p.grad is None for p in leaves if p not in state)
        with pytest.raises(ValueError, match="unloaded"):
            batch_flop_count(model, [3])
        training.load_adapter(tmp_path / "head")
        assert model.lora_adapters == (head, head)
        assert torch.equal(other, previous) and state[other] is moments
        assert all(a is b for a, b in zip(model.parameters(), leaves, strict=True))
        torch.testing.assert_close(
            model(ids), model(ids, adapter_slots=torch.ones_like(ids))
        )

        sft_step(training, [Microbatch(ids)])
        current = model.get_parameter("lm_head.lora_B.weight")
        assert state[current]["step"].item() == 1
        # Saved AdamW history continues exactly. Weights alone restart it.
        training.save_adapter(tmp_path / "resume", optimizer_state=True)
        sft_step(training, [Microbatch(ids)])
        expected = current.detach().clone()
        for kept in (True, False):
            training.load_adapter(tmp_path / "resume", optimizer_state=kept)
            assert (current in state) == kept
            sft_step(training, [Microbatch(ids)])
            assert torch.equal(current, expected) == kept
        training.save_adapter(tmp_path / "resume")
        with pytest.raises(ValueError, match="without optimizer state"):
            training.load_adapter(tmp_path / "resume", optimizer_state=True)
        before = model(ids).detach()
        key = next(iter(weights))
        save_file({**weights, key: weights[key][:1]}, file)
        with pytest.raises(ValueError, match="tensor"):
            training.load_adapter(tmp_path / "head")
        assert state[current]["step"].item() == 1
        torch.testing.assert_close(model(ids), before, rtol=0, atol=0)


def test_max_lora_config_validation() -> None:
    for conflict in (
        {"max_lora_rank": 4},
        {"lora_rank": 2},
        {"lora_adapters": [LoRAConfig(2)]},
    ):
        with pytest.raises(ValueError, match="max_lora_config"):
            build_test_gpt_oss(max_lora_config=LoRAConfig(4), **conflict)
    with pytest.raises(ValueError, match="alpha"):
        build_test_gpt_oss(max_lora_config=LoRAConfig(4, alpha=8))
    with pytest.raises(ValueError, match="no attention projections"):
        build_test_gpt_oss(max_lora_config=LoRAConfig(4, attn_targets=("invalid",)))


def test_limited_attention_slots_with_experts(tmp_path: Path) -> None:
    max_config = LoRAConfig(4, train_unembed=False, attn_targets=("q_proj", "v_proj"))
    model = build_test_gpt_oss(max_lora_config=max_config, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    assert not isinstance(model.lm_head, LoRALinear)
    subset = LoRAConfig(2, train_unembed=False, attn_targets=("v_proj",), alpha=8)
    with Trainer(model) as training:
        with pytest.raises(ValueError, match="train_unembed"):
            training.add_adapter(LoRAConfig(4))
        with pytest.raises(ValueError, match="k_proj"):
            training.add_adapter(
                LoRAConfig(4, train_unembed=False, attn_targets=("k_proj",))
            )
        training.add_adapter(subset)
        training.save_adapter(tmp_path)
        training.load_adapter(tmp_path, slot=1)
        assert model.lora_adapters == (subset, subset)


def test_attn_targets_select_projections_and_round_trip(tmp_path: Path) -> None:
    model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    subset = LoRAConfig(4, train_mlp=False, attn_targets=("v_proj", "q_proj"))
    with Trainer(model, lr=0.01) as training:
        with pytest.raises(ValueError, match="no attention projections"):
            training.add_adapter(LoRAConfig(4, attn_targets=("w_proj",)))
        training.add_adapter(LoRAConfig(4))
        training.add_adapter(subset, slot=1, seed=1)
        ranks = {
            layer.projection: layer.adapter_for_slot(1).rank
            for layer in model.modules()
            if isinstance(layer, LoRALinear) and layer.lora_target == "train_attn"
        }
        assert ranks == {"q_proj": 4, "k_proj": 0, "v_proj": 4, "o_proj": 0}
        sft_step(training, [Microbatch(ids, adapter_slots=torch.tensor([0, 1]))])
        training.save_adapter(tmp_path / "subset", slot=1)
        saved = json.loads((tmp_path / "subset" / "adapter_config.json").read_text())
        assert saved["target_modules"] == ["lm_head", "q_proj", "v_proj"]
        training.remove_adapter(slot=1)
        training.load_adapter(tmp_path / "subset", slot=1)
        assert model.lora_adapters[1] == subset


@reference_attention()
def test_capture_survives_reuse_and_resumes_in_a_larger_slot() -> None:
    model = build_test_gpt_oss(max_lora_rank=4)
    model.base_model_name_or_path = "fixtures/base"
    spec = LoRAConfig(3, alpha=5)
    with Trainer(model) as training:
        training.add_adapter(spec)
        training.forward_backward(Microbatch(A))
        training.optim_step()
        # Mimic a newly activated projection beside trained leaves.
        fresh = model.get_parameter("lm_head.lora_A.weight")
        del training.optimizer.state[fresh]
        snapshot = training.capture_adapter(optimizer_state=True)
        assert isinstance(snapshot, LoRASnapshot)
        assert snapshot.optimizer_state is not None
        assert not snapshot.optimizer_state["lm_head.lora_A.weight.step"].item()
        assert fresh not in training.optimizer.state
        head = model.get_parameter("lm_head.lora_B.weight")
        expected = head.detach()[:, :3].clone()
        training.remove_adapter()
        assert torch.equal(snapshot.weights["lm_head.lora_B.weight"], expected)
        for tensor in (*snapshot.weights.values(), *snapshot.optimizer_state.values()):
            assert tensor.device.type == "cpu" and not tensor.requires_grad

    other = build_test_gpt_oss(max_lora_rank=7, num_adapters=2)
    other.base_model_name_or_path = "fixtures/base"
    with Trainer(other) as training:
        training.add_adapter(LoRAConfig(2))
        training.restore_adapter(snapshot, slot=1)
        assert other.lora_adapters == (LoRAConfig(2), spec)
        assert (
            other.get_parameter("lm_head.extra_adapters.0.lora_A.weight")
            not in training.optimizer.state
        )
        again = training.capture_adapter(slot=1, optimizer_state=True)
        assert again is not None and again.config == snapshot.config
        torch.testing.assert_close(again.weights, snapshot.weights, atol=0, rtol=0)
        torch.testing.assert_close(
            again.optimizer_state, snapshot.optimizer_state, atol=0, rtol=0
        )

        batch = Microbatch(A, adapter_slots=torch.tensor([1]))
        training.forward_backward(batch)
        training.optim_step(slot=1)
        after = training.capture_adapter(slot=1, optimizer_state=True)
        training.forward_backward(batch)
        training.restore_adapter(snapshot, slot=1)
        assert all(p.grad is None for p in training._params[1])
        assert not training._counts[1].item()
        training.forward_backward(batch)
        training.optim_step(slot=1)
        replay = training.capture_adapter(slot=1, optimizer_state=True)
        assert after is not None and replay is not None
        torch.testing.assert_close(replay.weights, after.weights, atol=0, rtol=0)
        torch.testing.assert_close(
            replay.optimizer_state, after.optimizer_state, atol=0, rtol=0
        )
        training.restore_adapter(
            LoRASnapshot(snapshot.config, snapshot.weights), slot=1
        )
        assert not training.optimizer.state


@reference_attention()
def test_bad_snapshot_leaves_slot_and_pending_gradients_intact() -> None:
    model = build_test_gpt_oss(max_lora_rank=4)
    model.base_model_name_or_path = "fixtures/base"
    with Trainer(model) as training:
        training.add_adapter(LoRAConfig(3, train_mlp=False))
        sft_step(training, [Microbatch(A)])
        snapshot = training.capture_adapter(optimizer_state=True)
        assert snapshot is not None and snapshot.optimizer_state is not None
        training.forward_backward(Microbatch(B))
        head = model.get_parameter("lm_head.lora_B.weight")
        weight, gradient, history = (
            head.detach().clone(),
            head.grad,
            training.optimizer.state[head],
        )
        assert gradient is not None
        counts = training._counts.clone()
        snapshot.weights["base_model.model.lm_head.lora_B.weight"].zero_()
        key = "base_model.model.lm_head.lora_B.weight.exp_avg_sq"
        for bad, message in ((-1.0, "Negative Adam"), (1e45, "out-of-range")):
            snapshot.optimizer_state[key] = (
                snapshot.optimizer_state[key].double().fill_(bad)
            )
            with pytest.raises(ValueError, match=message):
                training.restore_adapter(snapshot)
            assert torch.equal(head, weight) and head.grad is gradient
            assert training.optimizer.state[head] is history
            assert torch.equal(training._counts, counts)


@reference_ep()
def _resume_distributed(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(41)
        model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
        model.base_model_name_or_path = "fixtures/base"
        layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
        config = TrainingConfig(parallelism=layout)
        batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]) + rank)]
        with Trainer(model, config, lr=0.01) as training:
            training.add_adapter(LoRAConfig(3), seed=42)
            state = training.optimizer.state
            sft_step(training, batch)
            sft_step(training, batch)
            training.save_adapter(root / "resumable", optimizer_state=True)
            sft_step(training, batch)
            leaves = list(state)
            expected = [p.detach().clone() for p in leaves]
            history = [{k: v.clone() for k, v in state[p].items()} for p in leaves]
            training.load_adapter(root / "resumable", optimizer_state=True)
            assert {int(entry["step"]) for entry in state.values()} == {2}
            sft_step(training, batch)
            for p, weight, entry in zip(leaves, expected, history, strict=True):
                assert torch.equal(p, weight)
                assert all(torch.equal(state[p][k], v) for k, v in entry.items())

            snapshot = training.capture_adapter(optimizer_state=True)
            assert (snapshot is None) == (rank != 0)
            snapshots = [snapshot]
            dist.broadcast_object_list(snapshots)
            snapshot = snapshots[0]
            assert snapshot is not None and snapshot.optimizer_state is not None
            training.restore_adapter(snapshot, slot=1)
            assert model.lora_adapters[1] == LoRAConfig(3)
            # Neither bad values nor divergent valid inputs can commit on one rank.
            if rank:
                snapshot.weights["lm_head.lora_B.weight"].add_(1)
            with pytest.raises(RuntimeError, match="Inconsistent"):
                training.restore_adapter(snapshot, slot=1)
            if rank:
                snapshot.optimizer_state["lm_head.lora_B.weight.exp_avg_sq"].fill_(-1)
            with pytest.raises(ValueError if rank else RuntimeError):
                training.restore_adapter(snapshot, slot=1)
            assert all(
                torch.equal(p, weight)
                for p, weight in zip(leaves, expected, strict=True)
            )

            # Ranks judge every saved row, so they refuse a bad file together.
            training.save_adapter(root / "bad", optimizer_state=True)
            file = root / "bad" / "loom_optimizer.safetensors"
            if rank == 0:
                saved = load_file(file)
                key = next(k for k, v in saved.items() if v.shape == (4,))
                save_file({**saved, key: torch.tensor([4.0, 4.0, 3.0, 3.0])}, file)
            dist.barrier()
            with pytest.raises(ValueError, match="whole step count"):
                training.load_adapter(root / "bad", optimizer_state=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_optimizer_state_resumes_distributed_experts(tmp_path: Path) -> None:
    run_cpu_workers(_resume_distributed, tmp_path)
    # A single process continues the same snapshot and writes the same file.
    model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    file = "loom_optimizer.safetensors"
    with Trainer(model) as training:
        training.load_adapter(tmp_path / "resumable", optimizer_state=True)
        steps = {int(entry["step"]) for entry in training.optimizer.state.values()}
        assert steps == {2}
        training.save_adapter(tmp_path / "serial", optimizer_state=True)
        saved = load_file(tmp_path / "resumable" / file)
        again = load_file(tmp_path / "serial" / file)
        assert saved.keys() == again.keys()
        assert all(torch.equal(saved[key], again[key]) for key in saved)

        # Every expert row must hold the same nonnegative whole step.
        key = next(k for k, v in saved.items() if k.endswith(".step") and len(v) > 1)
        for bad in ([3, 2, 2, 2], [-1] * 4, [0.5] * 4):
            save_file(
                {**saved, key: torch.tensor(bad).float()}, tmp_path / "serial" / file
            )
            with pytest.raises(ValueError, match="whole step count"):
                training.load_adapter(tmp_path / "serial", optimizer_state=True)
            state = training.optimizer.state.values()
            assert {int(entry["step"]) for entry in state} == {2}


@reference_ep()
def _swap_distributed(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(41)
        model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
        model.base_model_name_or_path = "fixtures/base"
        layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
        config = TrainingConfig(parallelism=layout)
        ids = torch.tensor([[1, 2, 3, 4]]) + rank
        with Trainer(model, config, lr=0.01) as training:
            training.add_adapter(LoRAConfig(3), seed=42)
            sft_step(training, [Microbatch(ids)])
            training.save_adapter(root / "original")
            expected = model(ids).detach()
            training.remove_adapter()
            training.load_adapter(root / "original", slot=1)
            assert not training.optimizer.state
            with pytest.raises(ValueError, match="unloaded"):
                sft_step(
                    training, [Microbatch(ids, adapter_slots=torch.tensor([rank]))]
                )
            actual = model(ids, adapter_slots=torch.ones_like(ids))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            routed = torch.ones_like(ids)
            sft_step(training, [Microbatch(ids, adapter_slots=torch.tensor([1]))])
            assert {int(s["step"]) for s in training.optimizer.state.values()} == {1}
            training.save_adapter(root / "stepped", slot=1, optimizer_state=True)
            training.load_adapter(root / "stepped", optimizer_state=True)
            # Both indices continue from the same weights and AdamW history.
            for slot in range(2):
                batch = Microbatch(ids, adapter_slots=torch.tensor([slot]))
                sft_step(training, [batch])
            torch.testing.assert_close(
                model(ids), model(ids, adapter_slots=routed), atol=0, rtol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_swap_distributed_experts(tmp_path: Path) -> None:
    run_cpu_workers(_swap_distributed, tmp_path)
