"""Unit tests for loom.export (canonical HF FFT & LoRA exporters)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch import nn

from loom.export import (
    _uninterleave_gate_up,
    build_peft_adapter_config,
    iter_canonical_hf_buckets,
    iter_canonical_lora_buckets,
)
from loom.layers.linear import Linear, attach_configured_lora
from loom.layers.lora_config import LoRAConfig
from loom.models.moe import ExpertBank


@dataclass
class _FakeGroup:
    _rank: int
    _size: int

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


@dataclass
class _FakeEP:
    group: _FakeGroup
    replica_group: Any = None


class _ToyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_proj = Linear(hidden, hidden, dtype=torch.bfloat16)
        self.gate_proj = Linear(hidden, hidden, dtype=torch.bfloat16)


class _ToyMLP(nn.Module):
    def __init__(
        self, hidden: int, inter: int, experts: int, expert_range: tuple[int, int]
    ) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden, inter, dtype=torch.bfloat16)
        self.experts = ExpertBank(
            hidden, inter, experts, expert_range=expert_range, dtype=torch.bfloat16
        )


class _ToyLayer(nn.Module):
    def __init__(
        self, hidden: int, inter: int, experts: int, expert_range: tuple[int, int]
    ) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(hidden)
        self.mlp = _ToyMLP(hidden, inter, experts, expert_range)


class _ToyLanguageModel(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden: int,
        inter: int,
        experts: int,
        expert_range: tuple[int, int],
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, hidden, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(
            [_ToyLayer(hidden, inter, experts, expert_range) for _ in range(num_layers)]
        )
        self.norm = nn.RMSNorm(hidden, dtype=torch.bfloat16)


class _ToyModelRoot(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden: int,
        inter: int,
        experts: int,
        expert_range: tuple[int, int],
    ) -> None:
        super().__init__()
        self.language_model = _ToyLanguageModel(
            num_layers, hidden, inter, experts, expert_range
        )


class _ToyMoEModel(nn.Module):
    base_model_name_or_path = "org/toy-moe"
    lora_attention_targets = ("q_proj", "self_attn.gate_proj")
    lora_mlp_targets = ("mlp.gate_proj",)
    lora_adapters: tuple[LoRAConfig, ...] = ()

    def __init__(
        self,
        num_layers: int = 4,
        hidden: int = 16,
        inter: int = 8,
        experts: int = 8,
        expert_range: tuple[int, int] = (0, 8),
    ) -> None:
        super().__init__()
        self.model = _ToyModelRoot(num_layers, hidden, inter, experts, expert_range)
        self.lm_head = Linear(hidden, 32, dtype=torch.bfloat16)
        self.expert_parallel: Any = None

    @property
    def toy_layers(self) -> list[_ToyLayer]:
        return [
            layer
            for layer in self.model.language_model.layers
            if isinstance(layer, _ToyLayer)
        ]


def test_uninterleave_gate_up_exact_inverse_of_loader() -> None:
    torch.manual_seed(0)
    num_experts, inter, hidden = 4, 12, 16
    hf_gate = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16)
    hf_up = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16)
    hf_stacked = torch.cat((hf_gate, hf_up), dim=1)

    # Exact loader.py interleave transform:
    loom_interleaved = (
        hf_stacked.unflatten(1, (2, inter)).transpose(1, 2).flatten(1, 2).contiguous()
    )

    out_gate, out_up = _uninterleave_gate_up(loom_interleaved, inter)
    assert torch.equal(out_gate, hf_gate)
    assert torch.equal(out_up, hf_up)


@pytest.mark.parametrize(
    ("world_size", "ep_size"),
    [(1, 1), (4, 1), (4, 4), (8, 4), (8, 2)],
)
def test_fft_exporter_disjoint_complete_coverage_across_ep_and_dp(
    monkeypatch: pytest.MonkeyPatch, world_size: int, ep_size: int
) -> None:
    num_layers, hidden, inter, total_experts = 4, 16, 8, 8
    per_ep = total_experts // ep_size

    # Build reference single-rank model to get expected tensor names and values.
    torch.manual_seed(7)
    ref = _ToyMoEModel(num_layers, hidden, inter, total_experts, (0, total_experts))
    # Initialize gate_up_proj with known interleaved values.
    expected_per_layer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for layer in ref.toy_layers:
        g = torch.randn(total_experts, inter, hidden, dtype=torch.bfloat16)
        u = torch.randn(total_experts, inter, hidden, dtype=torch.bfloat16)
        d = torch.randn(total_experts, hidden, inter, dtype=torch.bfloat16)
        stacked = torch.cat((g, u), dim=1)
        layer.mlp.experts.gate_up_proj.data.copy_(
            stacked.unflatten(1, (2, inter)).transpose(1, 2).flatten(1, 2)
        )
        layer.mlp.experts.down_proj.data.copy_(d)
        expected_per_layer.append((g, u, d))

    # Simulate each rank independently with its own EP slice.
    collected: dict[str, torch.Tensor] = {}
    for rank in range(world_size):
        ep_rank = rank % ep_size
        start, stop = ep_rank * per_ep, (ep_rank + 1) * per_ep
        m = _ToyMoEModel(num_layers, hidden, inter, total_experts, (start, stop))
        # Copy dense weights identically and local expert slice.
        for name, p in m.named_parameters():
            ref_p = ref.get_parameter(name)
            if ".experts." in name:
                p.data.copy_(ref_p.data[start:stop])
            else:
                p.data.copy_(ref_p.data)
        if ep_size > 1:
            m.expert_parallel = _FakeEP(_FakeGroup(ep_rank, ep_size))

        monkeypatch.setattr(
            "loom.export._rank_world", lambda _pg, r=rank: (r, world_size)
        )
        for bucket in iter_canonical_hf_buckets(m, target_bucket_bytes=1024):
            for name, tensor in bucket:
                assert name not in collected, f"Duplicate tensor emitted: {name}"
                collected[name] = tensor

    # Verify every dense tensor and every per-expert gate/up/down tensor is present and bit-exact.
    assert "model.language_model.embed_tokens.weight" in collected
    assert "lm_head.weight" in collected
    for lid in range(num_layers):
        g, u, d = expected_per_layer[lid]
        for e in range(total_experts):
            gp = collected[
                f"model.language_model.layers.{lid}.mlp.experts.{e}.gate_proj.weight"
            ]
            up = collected[
                f"model.language_model.layers.{lid}.mlp.experts.{e}.up_proj.weight"
            ]
            dp = collected[
                f"model.language_model.layers.{lid}.mlp.experts.{e}.down_proj.weight"
            ]
            assert torch.equal(gp, g[e])
            assert torch.equal(up, u[e])
            assert torch.equal(dp, d[e])


def test_lora_exporter_shared_outer_and_per_expert_ep_disjoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    world_size, ep_size = 4, 2
    total_experts = 4
    per_ep = total_experts // ep_size
    cfg = LoRAConfig(rank=4, alpha=8, train_attn=True, train_mlp=True)

    # Build reference model with ExpertLoRA attached.
    ref = _ToyMoEModel(
        num_layers=2,
        hidden=16,
        inter=8,
        experts=total_experts,
        expert_range=(0, total_experts),
    )
    attach_configured_lora(ref, (cfg,), expert_bank=True)
    for layer in ref.toy_layers:
        layer.mlp.experts.attach_lora((cfg.rank,), scales=(cfg.scale,))
    ref.lora_adapters = (cfg,)
    # Non-zero B factors so we test scaling + values.
    for name, p in ref.named_parameters():
        if p.requires_grad:
            p.data.uniform_(-0.1, 0.1)

    # Verify PEFT config qualifies self_attn.gate_proj vs mlp.gate_proj and includes experts.*.
    peft_live = build_peft_adapter_config(ref, slot=0, preserve_live_scale=True)
    assert peft_live["r"] == 4
    assert peft_live["lora_alpha"] == 4
    assert "self_attn.gate_proj" in peft_live["target_modules"]
    assert "mlp.gate_proj" in peft_live["target_modules"]
    assert "experts.gate_proj" in peft_live["target_modules"]
    assert "experts.up_proj" in peft_live["target_modules"]
    assert "experts.down_proj" in peft_live["target_modules"]

    peft_canonical = build_peft_adapter_config(ref, slot=0, preserve_live_scale=False)
    assert peft_canonical["lora_alpha"] == 8

    # Collect sharded LoRA tensors across 4 ranks (EP=2, peers=2) with zero EP all_gather.
    collected: dict[str, torch.Tensor] = {}
    for rank in range(world_size):
        ep_rank = rank % ep_size
        start, stop = ep_rank * per_ep, (ep_rank + 1) * per_ep
        m = _ToyMoEModel(
            num_layers=2,
            hidden=16,
            inter=8,
            experts=total_experts,
            expert_range=(start, stop),
        )
        attach_configured_lora(m, (cfg,), expert_bank=True)
        for layer in m.toy_layers:
            layer.mlp.experts.attach_lora((cfg.rank,), scales=(cfg.scale,))
        m.lora_adapters = (cfg,)
        m.expert_parallel = _FakeEP(_FakeGroup(ep_rank, ep_size))

        for name, p in m.named_parameters():
            ref_p = ref.get_parameter(name)
            if ".expert_lora." in name and p.ndim == 3:
                p.data.copy_(ref_p.data[start:stop])
            elif ".experts." in name and p.ndim == 3:
                p.data.copy_(ref_p.data[start:stop])
            else:
                p.data.copy_(ref_p.data)

        monkeypatch.setattr(
            "loom.export._rank_world", lambda _pg, r=rank: (r, world_size)
        )
        for bucket in iter_canonical_lora_buckets(m, slot=0, preserve_live_scale=True):
            for name, tensor in bucket:
                assert name not in collected, f"Duplicate LoRA tensor: {name}"
                assert tensor.dtype == torch.bfloat16
                collected[name] = tensor

    # Verify shared outer factors are 3D [1, ...] and per-expert factors are 2D for every expert.
    for lid in range(2):
        bank = f"base_model.model.model.language_model.layers.{lid}.mlp.experts"
        assert collected[f"{bank}.gate_proj.lora_A.weight"].shape == (1, 4, 16)
        assert collected[f"{bank}.up_proj.lora_A.weight"].shape == (1, 4, 16)
        assert collected[f"{bank}.down_proj.lora_B.weight"].shape == (1, 16, 4)
        for e in range(total_experts):
            assert collected[f"{bank}.{e}.gate_proj.lora_B.weight"].shape == (8, 4)
            assert collected[f"{bank}.{e}.up_proj.lora_B.weight"].shape == (8, 4)
            assert collected[f"{bank}.{e}.down_proj.lora_A.weight"].shape == (4, 8)
