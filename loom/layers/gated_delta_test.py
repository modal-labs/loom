from __future__ import annotations

from inspect import unwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loom.engine import PackedDocuments, _deterministic_training
from loom.kernels.attention.cp.exchange import HaloExchange
from loom.kernels.attention.cp.layout import document_zigzag_spans
from loom.kernels.attention.recurrent.scan import document_offsets
from loom.parallelism import ContextShard, ContiguousShard

from .adapter_routing import AdapterRouting, use_adapter_routing
from .gated_delta import GatedDeltaNet, _convolve, gated_norm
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
        # Long and short partial chunks, a complete chunk, and a shard
        # shorter than the convolution history, with mixed LoRA ranks.
        for target in (4284, 68, 1024, 4):
            _compare_packing(layer, group, target)


@_deterministic_training()
def _compare_packing(
    layer: GatedDeltaNet, group: dist.ProcessGroup, target: int
) -> None:
    """Pack an unrelated adapter before the same document on both CP ranks."""
    sizes = (4, 252, target)
    x = torch.randn(1, sum(sizes), 128, device="cuda", dtype=torch.bfloat16)

    def compute(neighbors: tuple[int, ...]) -> torch.Tensor:
        order = (*neighbors, 2)
        lengths = tuple(sizes[i] for i in order)
        packed = PackedDocuments.from_lengths(lengths, x.device)
        spans = document_zigzag_spans(lengths, group.size(), group.rank())
        owned = torch.cat([torch.arange(i, j, device=x.device) for i, j in spans])
        shard = ContextShard(
            group, packed.position_ids[:, owned], packed, spans[0][0], sum(lengths)
        )
        ids = (owned >= sum(lengths) - target).long()
        widths = tuple(n // group.size() for n in lengths)
        routing = AdapterRouting.from_documents(
            ids, widths, (0,) * len(neighbors) + (1,)
        )

        docs = x.split(sizes, dim=1)
        rows = torch.cat([docs[i] for i in order], dim=1)[:, owned].requires_grad_()
        with use_adapter_routing(routing):
            out = layer(rows, context_parallel=shard)
            with torch.no_grad():
                scored = layer(rows, context_parallel=shard)
            torch.testing.assert_close(out, scored, rtol=0, atol=0)
        return out[:, -widths[-1] :].detach()

    solo = compute(())
    for neighbors in ((0, 1), (1, 0), (1,)):
        torch.testing.assert_close(compute(neighbors), solo, rtol=0, atol=0)

    # Also check chronological order against the unsharded sequence.
    ids = torch.ones(target, device=x.device, dtype=torch.long)
    packed = PackedDocuments.from_lengths((target,), x.device)
    with torch.no_grad(), use_adapter_routing(AdapterRouting.from_tokens(ids, ids, 2)):
        full = layer(x[:, -target:], packed=packed)
    spans = document_zigzag_spans((target,), group.size(), group.rank())
    expected = torch.cat([full[:, i:j] for i, j in spans], dim=1)
    # CP and unsharded scans round their block boundaries differently.
    error = (solo.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.01


@pytest.mark.gpu(sm_min=90)
def test_packed_gated_delta() -> None:
    _compare(0, None)


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("trainable", [False, True])
def test_fp32_taps_are_fused(trainable: bool) -> None:
    # 3 * tap needs 25 bits. Subtracting its FP32 value leaves the rounding
    # error of -2**-23, or zero if the product was rounded before the sum.
    tap, rounded = 1 + 2**-23, 3 + 2**-21
    x = torch.tensor([1, 3], dtype=torch.bfloat16, device="cuda")
    weight = torch.tensor([0, 0, -rounded, tap], device="cuda").repeat(384, 1, 1)
    qkv, _ = _convolve(
        x.view(1, 2, 1).repeat(1, 1, 384),
        weight.requires_grad_(trainable),
        (128, 128, 128),
        HaloExchange(None, 3),
        None,
        *document_offsets((2,), x.device),
        silu=False,
        gdp_heads=0,
    )
    last = torch.cat(qkv, -1)[0, -1]
    assert last.unique().tolist() == [-(2**-23)]


@pytest.mark.gpu(sm_min=80)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("trainable", [False, True])
def test_gated_norm_is_independent_of_packed_row_count(
    activation: str, trainable: bool
) -> None:
    torch.manual_seed(721)
    # Adding a prefix crosses the 65,536-row boundary for the gate kernel.
    # The target includes an incomplete tile and spans multiple tiles per
    # program in a trainable gain's backward pass.
    packed, target, heads, width = 1500, 409, 47, 128
    eps = 1e-6
    norm = torch.nn.RMSNorm(
        width, eps=eps, device="cuda", dtype=torch.bfloat16
    ).requires_grad_(False)
    norm.weight.normal_(mean=1, std=0.25)
    norm.requires_grad_(trainable)
    x = torch.randn(1, packed, heads, width, device="cuda", dtype=torch.bfloat16)
    z = torch.randn_like(x.flatten(-2))
    dy = torch.randn_like(z)

    rows = x[:, -target:].requires_grad_()
    gate = z[:, -target:].requires_grad_()
    output = gated_norm(rows, gate, norm, activation)
    weights = (norm.weight,) if trainable else ()
    inputs = (rows, gate, *weights)
    grads = torch.autograd.grad(output, inputs, dy[:, -target:], retain_graph=True)
    replay = torch.autograd.grad(output, inputs, dy[:, -target:])
    torch.testing.assert_close(grads, replay, rtol=0, atol=0)
    packed_output = gated_norm(x, z, norm, activation)
    torch.testing.assert_close(packed_output[:, -target:], output, rtol=0, atol=0)
    solo = output, *grads

    rows = x[:, -target:].float().requires_grad_()
    gate = z[:, -target:].float().requires_grad_()
    normalized = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
    scale = torch.nn.functional.silu(gate) if activation == "silu" else gate.sigmoid()
    weight = norm.weight.float()
    expected = (normalized * weight).flatten(-2) * scale
    inputs = (rows, gate, weight) if trainable else (rows, gate)
    reference = torch.autograd.grad(expected, inputs, dy[:, -target:].float())
    for got, want in zip(solo, (expected, *reference), strict=True):
        torch.testing.assert_close(got.float(), want, rtol=0.005, atol=1e-5)


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        assert dist.group.WORLD is not None
        _compare(rank, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_gated_delta_uneven_context_parallel(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
