from __future__ import annotations

import json
from copy import deepcopy
from datetime import timedelta
from math import sqrt
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.adapters import scaled_factors
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.linear import LoRALinear
from loom.train import batch_flop_count, sft_step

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
    with torch.no_grad():
        for p in serial.parameters():
            if p.requires_grad:
                p.normal_(0, 0.03)
    model = deepcopy(serial)
    model.lora_adapters = (LoRAConfig(4, alpha=16),)
    model.base_model_name_or_path = "fixtures/base"
    outputs = [
        n for n, p in serial.named_parameters() if n.endswith(("_B", "_B.weight"))
    ]
    with torch.no_grad():
        for name in outputs:
            model.get_parameter(name).mul_(4)
    leaves = [p for p in serial.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(leaves, lr=1e-3, eps=EPS, weight_decay=0.3)
    with Trainer(model) as trainer:
        for group in trainer.optimizer.param_groups:
            group.update(eps=EPS, weight_decay=0.3)
        for _ in range(2):
            trainer.forward_backward(Microbatch(A))
            metrics = trainer.optim_step(max_grad_norm=0.05)
            adam.zero_grad(set_to_none=True)
            scaled = {name: 4 * serial.get_parameter(name) for name in outputs}
            logits = torch.func.functional_call(serial, scaled, (A,))
            F.cross_entropy(logits[0, :-1], A[0, 1:]).backward()
            norm = torch.nn.utils.clip_grad_norm_(leaves, 0.05)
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
        torch.testing.assert_close(
            saved["lm_head.lora_B.weight"],
            live["lm_head.lora_B.weight"] / 4,
            atol=0,
            rtol=0,
        )
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        trainer.load_adapter(tmp_path / "adapter", optimizer_state=True)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p, live[name], atol=0, rtol=0, msg=name)
        with pytest.raises(ValueError, match="Trainer.optim_step"):
            sft_step(trainer, [Microbatch(A)])


@reference_attention()
def test_alpha_scales_random_down_b_and_round_trips(tmp_path: Path) -> None:
    built = []
    for adapters in (None, [LoRAConfig(4, alpha=4)], [LoRAConfig(4, alpha=16)]):
        torch.manual_seed(47)
        built.append(build_test_gpt_oss(lora_adapters=adapters))
    base, serial, model = built
    model.base_model_name_or_path = "fixtures/base"
    downs = [n for n, _ in serial.named_parameters() if n.endswith(".down_B")]
    outputs = [
        n for n, p in serial.named_parameters() if n.endswith(("_B", "_B.weight"))
    ]

    def compare(atol: float, rtol: float) -> None:
        for name, p in model.named_parameters():
            if p.requires_grad:
                ref = serial.get_parameter(name) * (4 if name in outputs else 1)
                torch.testing.assert_close(p, ref, atol=atol, rtol=rtol, msg=name)

    # Only down_B is both random and scaled at initialization.
    assert downs and all(serial.get_parameter(n).count_nonzero() for n in downs)
    compare(atol=0, rtol=0)
    torch.testing.assert_close(model(A), base(A), atol=0, rtol=0)

    leaves = [p for p in serial.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(leaves, lr=1e-3, eps=EPS, weight_decay=0.3)
    with Trainer(model) as trainer:
        # Files hold PEFT's B. A power-of-two scale divides out exactly.
        trainer.save_adapter(tmp_path / "initial")
        saved = load_file(tmp_path / "initial/loom_adapter.safetensors")
        for name in downs:
            key = name.replace(".expert_lora.down_B", ".down_proj.lora_B.weight")
            torch.testing.assert_close(
                saved[key], serial.get_parameter(name), atol=0, rtol=0, msg=key
            )

        for group in trainer.optimizer.param_groups:
            group.update(eps=EPS, weight_decay=0.3)
        for _ in range(2):
            trainer.forward_backward(Microbatch(A))
            metrics = trainer.optim_step(max_grad_norm=0.05)
            adam.zero_grad(set_to_none=True)
            scaled = {name: 4 * serial.get_parameter(name) for name in outputs}
            logits = torch.func.functional_call(serial, scaled, (A,))
            F.cross_entropy(logits[0, :-1], A[0, 1:]).backward()
            norm = torch.nn.utils.clip_grad_norm_(leaves, 0.05)
            adam.step()
            assert metrics.grad_norm == pytest.approx(norm.item(), rel=1e-5)
        compare(atol=1e-6, rtol=1e-5)
        assert norm > 0.05

        live = {name: p.detach().clone() for name, p in model.named_parameters()}
        trainer.save_adapter(tmp_path / "adapter", optimizer_state=True)
        saved = load_file(tmp_path / "adapter/loom_adapter.safetensors")
        for name in downs:
            key = name.replace(".expert_lora.down_B", ".down_proj.lora_B.weight")
            torch.testing.assert_close(saved[key], live[name] / 4, atol=0, rtol=0)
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
    models = []
    for alpha in (4, 16):
        model = build_test_gpt_oss(max_lora_rank=6, num_adapters=2)
        with Trainer(model) as trainer:
            trainer.add_adapter(LoRAConfig(4, alpha=alpha), seed=7)
        models.append(model)
    unscaled, scaled = models
    banks = zip(unscaled.expert_banks(), scaled.expert_banks(), strict=True)
    for natural, bank in banks:
        expected, actual = natural.expert_lora, bank.expert_lora
        assert expected is not None and actual is not None
        bound = 1 / sqrt(bank.hidden_size)
        for name in ExpertLoRA.ZERO_FACTORS:
            assert not actual.get_parameter(name).any(), name
        for name in ("gate_A", "up_A"):
            drawn = actual.get_parameter(name)
            assert drawn[:4].count_nonzero() and drawn[:4].abs().max() <= bound
            assert not drawn[4:].any(), name
            torch.testing.assert_close(
                drawn, expected.get_parameter(name), atol=0, rtol=0, msg=name
            )
        down = expected.down_B[:, :4]
        assert down.count_nonzero() and down.abs().max() <= bound
        assert not actual.down_B[:, 4:].any()
        torch.testing.assert_close(actual.down_B, 4 * expected.down_B, atol=0, rtol=0)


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
            training.save_adapter(root / "initial")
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
    # A single process draws the same adapter, continues the same snapshot
    # and writes the same file.
    model = build_test_gpt_oss(max_lora_rank=4, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    file = "loom_optimizer.safetensors"
    with Trainer(model) as training:
        training.add_adapter(LoRAConfig(3), seed=42)
        training.save_adapter(tmp_path / "serial_initial")
        weights = "loom_adapter.safetensors"
        initial = load_file(tmp_path / "initial" / weights)
        expected = load_file(tmp_path / "serial_initial" / weights)
        assert initial.keys() == expected.keys()
        per_expert = ("gate_proj.lora_B", "up_proj.lora_B", "down_proj.lora_A")
        for key, value in initial.items():
            torch.testing.assert_close(value, expected[key], atol=0, rtol=0, msg=key)
            if key.endswith(tuple(f".experts.{f}.weight" for f in per_expert)):
                assert not value.any(), key
            elif key.endswith(".experts.down_proj.lora_B.weight"):
                assert value.count_nonzero(), key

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
