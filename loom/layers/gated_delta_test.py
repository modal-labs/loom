from __future__ import annotations

from inspect import unwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loom.engine import PackedDocuments, _deterministic_training
from loom.parallelism import ContiguousShard

from .adapter_routing import AdapterRouting, use_adapter_routing
from .gated_delta import GatedDeltaNet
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


@pytest.mark.gpu(sm_min=90)
def test_packed_gated_delta() -> None:
    _compare(0, None)


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        _compare(rank, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_gated_delta_uneven_context_parallel(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
