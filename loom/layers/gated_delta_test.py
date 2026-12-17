from __future__ import annotations

from collections.abc import Callable
from inspect import unwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loom.engine import PackedDocuments, _deterministic_training, _invariant_matmul
from loom.kernels.attention.cp_layout import document_zigzag_spans
from loom.parallelism import ContextShard, ContiguousShard

from .adapter_routing import AdapterRouting, use_adapter_routing
from .gated_delta import GatedDeltaNet, gated_norm
from .linear import LoRALinear


def _compare(rank: int, group: dist.ProcessGroup | None) -> None:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
    from transformers.models.qwen4_exp import modeling_qwen4_exp as q4

    torch.manual_seed(347)
    if group is None:
        hf = q35
        config = Qwen3_5TextConfig(
            hidden_size=128,
            intermediate_size=256,
            linear_num_key_heads=2,
            linear_num_value_heads=6,
        )
        reference = hf.Qwen3_5DecoderLayer(config, 0).linear_attn
    else:
        hf = q4
        config = q4.Qwen4ExpTextConfig(
            hidden_size=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            output_gate_type="sigmoid",
        )
        reference = hf.Qwen4ExpTextGatedDeltaNet(config, 0)
    # Slow decay makes a recurrent-state leak across documents easy to detect.
    with torch.no_grad():
        reference.A_log.uniform_(-4, -2)
        reference.dt_bias.zero_()
    reference.bfloat16()
    device = torch.device("cuda", torch.cuda.current_device())
    layer = GatedDeltaNet(config).to(device, torch.bfloat16)
    layer.load_state_dict(reference.state_dict())
    layer.recompute_gate = group is not None
    reference.float()
    docs = (65, 2, 128)
    x = torch.randn(1, sum(docs), 128, dtype=torch.bfloat16).float().requires_grad_()
    dy = torch.randn_like(x).bfloat16()
    # Transformers dispatches to FLA when installed. Force the independent FP32 oracle.
    with patch.object(
        hf, "torch_chunk_gated_delta_rule", unwrap(hf.torch_chunk_gated_delta_rule)
    ):
        expected = torch.cat([reference(row) for row in x.split(docs, 1)], 1)
        expected.backward(dy.float())
    packed = PackedDocuments.from_lengths(docs, device)
    owned = slice(None)
    shard = None
    if group is not None:
        widths = (98, 97)
        start = sum(widths[:rank])
        owned = slice(start, start + widths[rank])
        shard = ContiguousShard(
            group, packed.position_ids[:, owned], packed, start, sum(widths), widths
        )
        packed = None
    local = x[:, owned].detach().to(device, torch.bfloat16).requires_grad_()
    with _deterministic_training():
        with torch.inference_mode():
            prediction = layer(local, packed=packed, context_parallel=shard)
        actual = layer(local, packed=packed, context_parallel=shard)
        actual.backward(dy[:, owned].to(device))
        torch.testing.assert_close(actual.detach(), prediction, rtol=0, atol=0)
        # LoRA freezes the convolution. Check the saved SiLU preactivation
        # path against FLA, including the halo adjoint across the CP split.
        layer.conv1d.requires_grad_(False)
        # Nonzero RoPE offsets must not expose the preceding document's taps.
        if packed is not None:
            packed.position_ids.add_(11)
        frozen = layer(local, packed=packed, context_parallel=shard)
        (dx,) = torch.autograd.grad(frozen, local, dy[:, owned].to(device))
        layer.conv1d.requires_grad_(True)
        torch.testing.assert_close(frozen, actual, rtol=0, atol=0)
        torch.testing.assert_close(dx, local.grad, rtol=0.02, atol=0.001)
    assert local.grad is not None and x.grad is not None
    pairs = {
        "output": (actual, expected[:, owned]),
        "dx": (local.grad, x.grad[:, owned]),
    }
    for name, param in layer.named_parameters():
        grad = reference.get_parameter(name).grad
        assert param.grad is not None and grad is not None
        if group is not None:
            dist.all_reduce(param.grad, group=group)
        pairs[name] = param.grad, grad
    for name, (got, want) in pairs.items():
        err = (got.detach().float().cpu() - want).norm() / want.norm()
        assert err < 0.045, f"{name} relative L2 {err.item()}"

    # A hook forces ordinary module calls for the reference. Exercise all
    # ten adapter gradients with nonzero updates and gate checkpointing.
    layer.requires_grad_(False)
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        ranks = (32,) if group is None else (16, 32)
        adapter = LoRALinear(
            getattr(layer, name), rank=32, num_adapters=len(ranks), slot_ranks=ranks
        )
        for i in range(len(ranks)):
            torch.nn.init.normal_(adapter.adapter_for_slot(i).lora_B.weight, std=0.05)
        setattr(layer, name, adapter)
    inputs = (local, *(p for p in layer.parameters() if p.requires_grad))
    routing = None
    if group is not None:
        ids = (torch.arange(local.size(1), device=device) >= 33).long()
        routing = AdapterRouting.from_tokens(ids, ids, 2)
    with _deterministic_training(), use_adapter_routing(routing):
        layer.recompute_gate = False
        with layer.in_proj_qkv.register_forward_hook(lambda *_: None):
            ordinary = layer(local, packed=packed, context_parallel=shard)
            grads = torch.autograd.grad(ordinary, inputs, dy[:, owned].to(device))
        layer.recompute_gate = True
        fast = layer(local, packed=packed, context_parallel=shard)
        actual_grads = torch.autograd.grad(fast, inputs, dy[:, owned].to(device))
    for got, want in zip((fast, *actual_grads), (ordinary, *grads), strict=True):
        assert (got.float() - want.float()).norm() < 0.015 * want.float().norm()

    if group is not None:
        # Cover intra-GPU cuts on long documents, ragged packs, and a
        # target whose first half is shorter than the convolution history.
        _compare_packing(layer, group, (68, 4284))
        _compare_packing(layer, group, (4, 68, 252, 1024))
        _compare_packing(layer, group, (128, 68, 72, 4))


@_deterministic_training()
@_invariant_matmul()
def _compare_packing(
    layer: GatedDeltaNet, group: dist.ProcessGroup, sizes: tuple[int, ...]
) -> None:
    """Pack an unrelated adapter before the same document on both CP ranks."""
    x = torch.randn(1, sum(sizes), 128, device="cuda", dtype=torch.bfloat16)
    probe = torch.randn_like(x)
    params = tuple(
        tuple(
            p
            for name, p in layer.named_parameters()
            if p.requires_grad and ("extra_adapters" in name) == bool(slot)
        )
        for slot in range(2)
    )
    assert len(params[1]) == 10

    def compute(neighbors: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        order = (*neighbors, len(sizes) - 1)
        lengths = tuple(sizes[i] for i in order)
        packed = PackedDocuments.from_lengths(lengths, x.device)
        spans = document_zigzag_spans(lengths, group.size(), group.rank())
        owned = torch.cat([torch.arange(i, j, device=x.device) for i, j in spans])
        shard = ContextShard(
            group, packed.position_ids[:, owned], packed, spans[0][0], sum(lengths)
        )
        ids = (owned >= sum(lengths) - sizes[-1]).long()
        widths = tuple(n // group.size() for n in lengths)
        routing = AdapterRouting.from_documents(
            ids, widths, (0,) * len(neighbors) + (1,)
        )

        def local(tensor: torch.Tensor) -> torch.Tensor:
            docs = tensor.split(sizes, dim=1)
            return torch.cat([docs[i] for i in order], dim=1)[:, owned]

        rows = local(x).requires_grad_()
        with routing.accumulate_documents(params) as route, use_adapter_routing(route):
            out = layer(rows, context_parallel=shard)
            with torch.no_grad():
                scored = layer(rows, context_parallel=shard)
            torch.testing.assert_close(out, scored, rtol=0, atol=0)
            dx, *dw = torch.autograd.grad(out, (rows, *params[1]), local(probe))
        return out[:, -widths[-1] :], dx[:, -widths[-1] :], *dw

    neighbors = tuple(range(len(sizes) - 1))
    mixed = compute(neighbors)
    solo = compute(())
    assert all(grad.count_nonzero() for grad in solo[1:])
    torch.testing.assert_close(mixed, solo, rtol=0, atol=0)
    if len(neighbors) > 1:
        torch.testing.assert_close(compute(neighbors[::-1]), solo, rtol=0, atol=0)
        torch.testing.assert_close(compute(neighbors[1:]), solo, rtol=0, atol=0)

    # Also check chronological order against the unsharded sequence.
    ids = torch.ones(sizes[-1], device=x.device, dtype=torch.long)
    packed = PackedDocuments.from_lengths(sizes[-1:], x.device)
    with torch.no_grad(), use_adapter_routing(AdapterRouting.from_tokens(ids, ids, 2)):
        full = layer(x[:, -sizes[-1] :], packed=packed)
    spans = document_zigzag_spans(sizes[-1:], group.size(), group.rank())
    expected = torch.cat([full[:, i:j] for i, j in spans], dim=1)
    # CP and unsharded scans round their block boundaries differently.
    error = (solo[0].float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.01


@pytest.mark.gpu(sm_min=90)
def test_packed_gated_delta() -> None:
    _compare(0, None)


@pytest.mark.gpu(sm_min=80)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_gated_norm_is_independent_of_packed_row_count(activation: str) -> None:
    torch.manual_seed(721)
    # Adding a prefix crosses the 65,536-row boundary for the gate kernel.
    packed, target, heads, width = 1500, 127, 48, 128
    eps = 1e-6
    norm = torch.nn.RMSNorm(
        width, eps=eps, device="cuda", dtype=torch.bfloat16
    ).requires_grad_(False)
    norm.weight.normal_(mean=1, std=0.25)
    x = torch.randn(1, packed, heads, width, device="cuda", dtype=torch.bfloat16)
    z = torch.randn_like(x.flatten(-2))
    dy = torch.randn_like(z)

    def compute(tokens: int) -> tuple[torch.Tensor, ...]:
        rows = x[:, -tokens:].requires_grad_()
        gate = z[:, -tokens:].requires_grad_()
        ids = (torch.arange(tokens, device=x.device) >= tokens - target).long()
        with use_adapter_routing(AdapterRouting.from_tokens(ids, ids, 2)):
            output = gated_norm(rows, gate, norm, activation)
        dx, dz = torch.autograd.grad(output, (rows, gate), dy[:, -tokens:])
        return output[:, -target:], dx[:, -target:], dz[:, -target:]

    solo = compute(target)
    torch.testing.assert_close(compute(packed), solo, rtol=0, atol=0)

    rows = x[:, -target:].float().requires_grad_()
    gate = z[:, -target:].float().requires_grad_()
    normalized = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
    scale = torch.nn.functional.silu(gate) if activation == "silu" else gate.sigmoid()
    expected = (normalized * norm.weight.float()).flatten(-2) * scale
    dx, dz = torch.autograd.grad(expected, (rows, gate), dy[:, -target:].float())
    for got, want in zip(solo, (expected, dx, dz), strict=True):
        torch.testing.assert_close(got.float(), want, rtol=0.005, atol=1e-5)


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
@_invariant_matmul()
def test_input_projections_are_independent_of_neighbor_adapter() -> None:
    from transformers import Qwen3_5TextConfig

    torch.manual_seed(42)
    config = Qwen3_5TextConfig(
        hidden_size=512, linear_num_key_heads=2, linear_num_value_heads=8
    )
    layer = GatedDeltaNet(config).to("cuda", torch.bfloat16).requires_grad_(False)
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
        projection = LoRALinear(getattr(layer, name), rank=32, num_adapters=3)
        for i, rank in enumerate((32, 16, 0)):
            factors = projection.adapter_for_slot(i)
            factors.rank = rank
            torch.nn.init.normal_(factors.lora_B.weight, std=0.05)
        setattr(layer, name, projection)

    x = torch.randn(
        1, 257, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    target = 137
    neighbor = (torch.arange(x.size(1), device=x.device) >= target).long()

    def project(slot: int) -> tuple[torch.Tensor, ...]:
        ids = neighbor * slot
        with use_adapter_routing(AdapterRouting.from_tokens(ids, ids, 3)):
            qkv, decay, update, gate = layer._inputs(x)
        assert gate is not None
        return tuple(t[:, :target] for t in (qkv, decay, update, gate))

    reference = project(0)
    probes = tuple(torch.randn_like(t) for t in reference)
    (expected_dx,) = torch.autograd.grad(reference, x, probes)
    for slot in (1, 2):
        outputs = project(slot)
        (dx,) = torch.autograd.grad(outputs, x, probes)
        torch.testing.assert_close(outputs, reference, rtol=0, atol=0)
        torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)


def _compare_direct(_rank: int, group: dist.ProcessGroup) -> None:
    from transformers import Qwen3_5TextConfig

    from . import gated_delta

    torch.manual_seed(127)
    config = Qwen3_5TextConfig(
        hidden_size=128, linear_num_key_heads=2, linear_num_value_heads=8
    )
    layer = GatedDeltaNet(config).to("cuda", torch.bfloat16).requires_grad_(False)
    layer.A_log.fill_(-6)
    layer.recompute_gate = True
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        projection = LoRALinear(getattr(layer, name), rank=16, num_adapters=2)
        for slot in range(2):
            torch.nn.init.normal_(
                projection.adapter_for_slot(slot).lora_B.weight, std=0.05
            )
        setattr(layer, name, projection)
    # The first target is shorter than two full chunks. The second ends
    # in a partial chunk after several backward windows.
    with patch.object(
        gated_delta, "direct_delta_rule", wraps=gated_delta.direct_delta_rule
    ) as direct:
        for target in (68, 4284):
            direct.reset_mock()
            _compare_packing(layer, group, (4, 252, target))
            direct.assert_called()


def _worker(
    rank: int, rendezvous: str, compare: Callable[[int, dist.ProcessGroup], None]
) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        assert dist.group.WORLD is not None
        compare(rank, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_gated_delta_uneven_context_parallel(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), _compare), nprocs=2)


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_direct_handoff_repacking(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(), _compare_direct), nprocs=2)
