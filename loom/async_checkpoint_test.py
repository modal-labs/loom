from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.checkpoint import _write_snapshot
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention


@reference_attention()
def _save_distributed(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    torch.manual_seed(71)
    model = build_test_gpt_oss(eager=False, max_lora_rank=4, num_adapters=2)
    model.base_model_name_or_path = "fixtures/base"
    cfg = TrainingConfig(
        parallelism=Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2),
        head_chunk_size=4,
        ep_backend="torch",
    )
    batch = Microbatch(
        torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]]),
        packed=PackedDocuments.from_lengths((4, 4), "cpu"),
        adapter_slots=torch.tensor([0, 1]),
    )
    with Trainer(model, cfg) as t:
        t.add_adapter(LoRAConfig(3), slot=0)
        t.add_adapter(LoRAConfig(4), slot=1)
        t.forward_backward(batch)
        t.optim_step()
        t.forward_backward(batch)
        t.optim_step(slot=0)
        pending = [p.grad.clone() for p in t._params[1] if p.grad is not None]
        assert pending
        t.save_adapter(root / "sync", optimizer_state=True)
        release = Event()

        def delay(*args: Any) -> None:
            assert release.wait(15)
            _write_snapshot(*args)

        try:
            with patch("loom.checkpoint._write_snapshot", delay):
                save = t.save_adapter_async(root / "async", optimizer_state=True)
            t.remove_adapter(slot=0)
            t.add_adapter(LoRAConfig(1, train_mlp=False), slot=0)
            torch.testing.assert_close(
                [p.grad for p in t._params[1] if p.grad is not None],
                pending,
                rtol=0,
                atol=0,
            )
            t.optim_step(slot=1)
            t.forward_backward(batch)
            t.optim_step()
            if rank == 0:
                assert not (root / "async").exists()
        finally:
            release.set()
        save.wait()
        for path in (root / "sync").iterdir():
            copy = root / "async" / path.name
            if path.suffix == ".json":
                assert copy.read_bytes() == path.read_bytes()
            else:
                torch.testing.assert_close(
                    load_file(path), load_file(copy), atol=0, rtol=0
                )
        t.load_adapter(root / "async", optimizer_state=True)
        assert model.lora_adapters[0] == LoRAConfig(3)
        assert {int(t.optimizer.state[p]["step"]) for p in t._params[0]} == {2}

        # Mismatched gather schedules and rank-local errors must not strand peers.
        for export in (t.save_adapter, t.save_adapter_async):
            with pytest.raises(RuntimeError, match="Inconsistent"):
                export(root / "mismatch", slot=rank)
            with pytest.raises(RuntimeError, match="Inconsistent"):
                export(root / "mismatch", optimizer_state=bool(rank))
            with pytest.raises(ValueError if rank else RuntimeError):
                export(root / "invalid", slot=2 if rank else 0)
        with patch("loom.checkpoint._write_snapshot", side_effect=OSError("injected")):
            bad = t.save_adapter_async(root / "error")
        with pytest.raises(RuntimeError if rank else OSError):
            bad.wait()
        with pytest.raises(RuntimeError, match="already failed"):
            bad.wait()
        t.forward_backward(batch)
        assert t.optim_step().grad_norm > 0
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_snapshot_survives_slot_reuse_and_propagates_errors(tmp_path: Path) -> None:
    run_cpu_workers(_save_distributed, tmp_path)


def test_new_save_and_close_drain_outstanding_writes(tmp_path: Path) -> None:
    model = build_test_gpt_oss(max_lora_rank=3)
    model.base_model_name_or_path = "fixtures/base"
    with Trainer(model) as t:
        t.add_adapter(LoRAConfig(2, train_mlp=False))
        t.save_adapter_async(tmp_path / "head", optimizer_state=True)
        t.save_adapter_async(tmp_path / "head")
        assert (tmp_path / "head/adapter_model.safetensors").is_file()
    assert not (tmp_path / "head/loom_optimizer.safetensors").exists()
    with pytest.raises(OSError, match="injected"), Trainer(model) as t:
        with patch("loom.checkpoint._write_snapshot", side_effect=OSError("injected")):
            t.save_adapter_async(tmp_path / "error")
