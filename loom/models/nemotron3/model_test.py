from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loom._testing import run_cpu_workers
from loom.checkpoint import load_adapter, save_adapter
from loom.engine import Microbatch, PackedDocuments, train_step
from loom.flops import FlopBatch
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.parallelism import ExpertParallel, Parallelism, expert_shards
from loom.train import (
    ActivationCheckpointing,
    TrainingConfig,
    prepare_model,
    training_optimizer,
)

from .checkpoint import PRESETS, Nemotron3Config
from .model import Nemotron3
from .parity_test import SHAPES, build, fused_scan_only, pin_routes, randomize


def _test_model(c: Nemotron3Config, dtype: torch.dtype = torch.float32) -> Nemotron3:
    torch.manual_seed(607)
    model = build(c, dtype).requires_grad_(False)
    model.attach_adapters((LoRAConfig(2), LoRAConfig(3)))
    randomize(model)
    return model


@pytest.mark.parametrize("shape", ["moe", "latent"])
def test_ungated_expert_adapter_roundtrip(tmp_path: Path, shape: str) -> None:
    model = _test_model(SHAPES[shape])
    destination = tmp_path / "adapter"
    save_adapter(model, destination, base_model_name_or_path="tiny", adapter_slot=1)
    metadata = json.loads((destination / "loom_adapter_config.json").read_text())
    assert set(metadata["expert_axis"]) == {"up_proj", "down_proj"}
    copy = deepcopy(model)
    with torch.no_grad():
        for p in copy.parameters():
            if p.requires_grad:
                p.zero_()
    load_adapter(copy, destination, base_model_name_or_path="tiny", adapter_slot=1)
    restored = dict(copy.named_parameters())
    for name, p in model.named_parameters():
        if "extra_adapters.0." in name:
            torch.testing.assert_close(restored[name], p)


@pytest.mark.parametrize("name", PRESETS)
def test_preset_lora_and_causal_flops(name: str) -> None:
    adapter = LoRAConfig(8)
    model = build_model(name, device="meta", lora_adapters=[adapter])
    assert isinstance(model, Nemotron3)
    assert len(model.decoder_layers()) == len(PRESETS[name].layout.layers_block_type)
    assert model.lm_head.weight.requires_grad is False
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

    def work(*lengths: int) -> int:
        return model.flop_count(FlopBatch(lengths=lengths, lora=adapter)).total

    assert work(127) + work(257) == work(127, 257) < work(384)


def test_dense_nano_expert_diagnostics_and_parallelism() -> None:
    model = build_model("nemotron3-nano-4b", device="meta")
    assert isinstance(model, Nemotron3)
    config = TrainingConfig()
    assert model.expert_precision(config.experts, pretrained=False) == {}
    assert model.precision_metrics(config, pretrained=False) == {}
    with pytest.raises(ValueError, match="require a routed model"):
        model.expert_row_counts(torch.zeros((1, 2), dtype=torch.long))

    assert config.parallelism.configure_experts(model) is None
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value = 2
    with pytest.raises(ValueError, match="requires a routed model"):
        Parallelism(num_gpus=2, ep=2).configure_experts(
            model, expert_parallel=ExpertParallel(group, None)
        )


def _check_parallel_update(shape: str, fsdp: int, device: torch.device) -> None:
    cuda = device.type == "cuda"
    c = SHAPES[shape]
    # The trainer groups documents by adapter. Wherever the long one lands, it
    # covers more than half the pack and so straddles the two context shards,
    # while the short ones each start and end on a single rank.
    if cuda:
        dtype, lengths = torch.bfloat16, (61, 250, 70)
        # The default kernels, saved preactivations and expert transport.
        options = TrainingConfig(microbatch_tokens=512)
    else:
        dtype, lengths = torch.float32, (5, 21, 6)
        # Replay every collective inside a layer during backward.
        options = TrainingConfig(
            activation_checkpointing=ActivationCheckpointing.LAYER, ep_backend="torch"
        )
    serial = _test_model(c, dtype)
    if cuda:
        pin_routes(serial, c.num_experts_per_tok)
    serial.to(device)
    model = deepcopy(serial)
    ep = 2 if c.n_routed_experts else 1
    mesh = Parallelism(num_gpus=2, cp=2, ep=ep, fsdp=fsdp)
    serial.configure_training(options)
    prepare_model(model, replace(options, parallelism=mesh))
    group = mesh.create_context_group()
    runner, optimizer = training_optimizer(model, device, 1e-4, parallelism=mesh)
    reference = torch.optim.AdamW(
        (p for p in serial.parameters() if p.requires_grad), lr=1e-4
    )
    batch = Microbatch(
        torch.arange(sum(lengths), device=device)[None] % (serial.vocab_size - 1) + 1,
        packed=PackedDocuments.from_lengths(lengths, device),
        adapter_slots=torch.tensor([0, 1, 1], device=device),
    )
    expected = train_step(serial, reference, [batch])
    actual = train_step(runner, optimizer, [batch], context_group=group)
    assert actual.target_tokens == expected.target_tokens == sum(lengths) - 3
    sharded = expert_shards(model) if ep > 1 else set()
    rank = dist.get_rank()
    pairs = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            grad = serial.get_parameter(name).grad
            assert p.grad is not None and grad is not None, name
            pairs[name] = p.grad, grad.chunk(ep)[rank] if p in sharded else grad
    if not cuda:
        assert (actual.loss, actual.grad_norm) == pytest.approx(
            (expected.loss, expected.grad_norm), rel=5e-5
        )
        for name, (got, want) in pairs.items():
            torch.testing.assert_close(got, want, rtol=5e-5, atol=2e-6, msg=name)
        return
    got, want = (
        torch.cat([pair[i].flatten().float() for pair in pairs.values()])
        for i in (0, 1)
    )
    error = ((got - want).norm() / want.norm()).item()
    if rank == 0:
        print(
            f"{shape} CP2 EP{ep} FSDP{fsdp} BF16 loss {actual.loss:.6f}/"
            f"{expected.loss:.6f}, gradient relative L2 {error:.4g}"
        )
    assert actual.loss == pytest.approx(expected.loss, abs=2e-3)
    assert error < 0.015


def _parallel_worker(rank: int, path: str, shape: str, fsdp: int, cuda: bool) -> None:
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(1)
    dist.init_process_group(
        "nccl" if cuda else "gloo", init_method=path, rank=rank, world_size=2
    )
    try:
        with fused_scan_only() if cuda else reference_attention():
            _check_parallel_update(shape, fsdp, device)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fsdp", [1, 2])
@pytest.mark.parametrize("shape", SHAPES)
def test_cp_ep_fsdp_match_serial_adapter_gradients(
    tmp_path: Path, shape: str, fsdp: int
) -> None:
    run_cpu_workers(_parallel_worker, (tmp_path / "dist").as_uri(), shape, fsdp, False)


@pytest.mark.gpu(count=2, sm=(100, 103))
@pytest.mark.parametrize("shape", SHAPES)
def test_cuda_cp_ep_fsdp_match_serial_adapter_gradients(
    tmp_path: Path, shape: str
) -> None:
    args = ((tmp_path / "dist").as_uri(), shape, 2, True)
    mp.spawn(_parallel_worker, args=args, nprocs=2)
