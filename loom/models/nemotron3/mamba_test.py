from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments
from loom.kernels.attention.ssd import Segments
from loom.layers.linear import LoRALinear
from loom.parallelism import ContiguousShard

from .checkpoint import Nemotron3Config
from .mamba import Mamba2, _conv_positions


def test_cached_conv_positions_after_inference() -> None:
    segments = Segments((2, 3), prefix=3)
    device = torch.device("cpu")
    with torch.inference_mode():
        _conv_positions(segments, device)
    # The fused convolution saves this cached index for backward.
    positions = _conv_positions(segments, device)
    weights = torch.ones(5, requires_grad=True)
    weights.index_select(0, positions).sum().backward()
    torch.testing.assert_close(weights.grad, torch.ones_like(weights))


def _compare(
    device: torch.device, group: dist.ProcessGroup | None, *, lora: bool
) -> None:
    torch.manual_seed(214)
    # The fused CUDA kernels work on 128-channel tiles. A head width that is
    # not a power of two matches Nano-4B.
    config = Nemotron3Config(
        hidden_size=64,
        mamba_num_heads=8,
        mamba_head_dim=80 if device.type == "cuda" else 16,
        ssm_state_size=32,
        n_groups=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        layers_block_type=("mamba",),
        chunk_size=16,
    )
    layer = Mamba2(config)
    # Slow decay makes gradients from a later shard visible on earlier ranks.
    with torch.no_grad():
        layer.A_log.fill_(-2)
        layer.dt_bias.fill_(-1)
        layer.D.fill_(0.1)
    options = asdict(config)
    options["layers_block_type"] = ["linear_attention"]
    reference = NemotronHMamba2Mixer(NemotronHConfig(**options), layer_idx=0).eval()
    reference.load_state_dict(layer.state_dict())
    if lora:
        layer.requires_grad_(False)
        reference.requires_grad_(False)
        for name in ("in_proj", "out_proj"):
            adapter = LoRALinear(getattr(layer, name), rank=8)
            nn.init.normal_(adapter.lora_B.weight, std=0.05)
            setattr(layer, name, adapter)
            setattr(reference, name, deepcopy(adapter))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    layer.to(dtype)
    reference.load_state_dict(layer.state_dict())
    layer.to(device)
    layer.recompute_gate = True

    docs = (7, 65, 3)
    packed = PackedDocuments.from_lengths(docs, device)
    x = torch.randn(1, sum(docs), config.hidden_size).to(dtype).float().requires_grad_()
    dy = torch.randn_like(x).to(dtype)
    expected = torch.cat([reference(row) for row in x.split(docs, 1)], 1)
    expected.backward(dy.float())

    owned = slice(None)
    shard = None
    if group is not None:
        widths = (24, 51) if group.size() == 2 else (24, 1, 50)
        start = sum(widths[: group.rank()])
        owned = slice(start, start + widths[group.rank()])
        shard = ContiguousShard(
            group, packed.position_ids[:, owned], packed, start, sum(docs), widths
        )
        packed = None
    local = x[:, owned].detach().to(device, dtype).requires_grad_()
    actual = layer(local, packed=packed, context_parallel=shard)
    actual.backward(dy[:, owned].to(device))
    assert local.grad is not None and x.grad is not None
    pairs = {
        "output": (actual, expected[:, owned]),
        "dx": (local.grad, x.grad[:, owned]),
    }
    for name, p in layer.named_parameters():
        if p.requires_grad:
            ref_grad = reference.get_parameter(name).grad
            assert p.grad is not None and ref_grad is not None, name
            if group is not None:
                dist.all_reduce(p.grad, group=group)
            pairs[name] = p.grad, ref_grad
    for name, (got, want) in pairs.items():
        err = (got.detach().float().cpu() - want).norm() / want.norm().clamp_min(1e-8)
        assert err < (0.04 if device.type == "cuda" else 3e-5), (name, err.item())


def test_packed_mamba_matches_transformers() -> None:
    _compare(torch.device("cpu"), None, lora=False)


def _worker(rank: int, path: str, backend: str, nprocs: int) -> None:
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, rank=rank, world_size=nprocs, init_method=path)
    try:
        assert dist.group.WORLD is not None
        for lora in (False, True):
            _compare(device, dist.group.WORLD, lora=lora)
    finally:
        dist.destroy_process_group()


def test_mamba_packed_uneven_cp(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "cp").as_uri(), "gloo", 3, nprocs=3)


@pytest.mark.gpu(count=2, sm_min=80)
def test_mamba_cuda_scan_and_cp(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "cp").as_uri(), "nccl", 2), nprocs=2)
