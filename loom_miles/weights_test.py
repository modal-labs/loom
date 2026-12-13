from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.parallelism import Parallelism
from loom.train import training_optimizer


def test_miles_rollout_buckets() -> None:
    miles = pytest.importorskip(
        "miles.backends.training_utils.weight_update.hf_weight_iterator"
    )
    from loom_miles.weights import LoomWeightIterator

    model = build_test_gpt_oss(dtype=torch.bfloat16, lora_rank=4, lora_scope="tinker")
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_()
    iterator = LoomWeightIterator.build(
        Namespace(
            update_weight_buffer_size=4096, sglang_experts_shared_outer_loras=True
        ),
        model,
        required_placement=miles.WeightUpdatePlacement(gather_pp=True),
        model_name="gpt_oss",
        quantization_config={"quant_method": "mxfp4"},
    )
    with pytest.raises(ValueError, match="Full weight updates"):
        list(iterator.iter_hf_weights(None))
    assert iterator.materialize_adapter(None, materialize=False) == {}
    buckets = iterator.iter_hf_weights(
        None, include_base=False, adapters=[("miles_lora", None)]
    )
    weights = dict(item for bucket in buckets for item in bucket)
    expected = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        value = p.detach().bfloat16()
        if ".expert_lora." in name:
            bank, attr = name.split(".expert_lora.")
            proj, factor = attr.split("_")
            name = f"{bank}.{proj}_proj.lora_{factor}.weight"
            if attr in ("gate_A", "up_A", "down_B"):
                value = value.unsqueeze(0)
        expected[f"miles_lora:{name}"] = value
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)


def _ep_round_trip(rank: int, root: Path) -> None:
    from miles.backends.training_utils.weight_update.hf_weight_iterator import (
        WeightUpdatePlacement,
    )

    from loom.kernels.rounding_rng import SeedGenerator
    from loom_miles import checkpoint
    from loom_miles.weights import LoomWeightIterator

    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2
    )
    try:

        def publish(model: torch.nn.Module, *, sender: bool) -> dict:
            iterator = LoomWeightIterator.build(
                Namespace(update_weight_buffer_size=4096),
                model,
                required_placement=WeightUpdatePlacement(gather_pp=True),
                model_name="gpt_oss",
                quantization_config=None,
            )
            if model.num_adapters:
                return iterator.materialize_adapter(None, materialize=sender)
            return dict(
                item
                for bucket in iterator.iter_hf_weights(None, materialize=sender)
                for item in bucket
            )

        # Full BF16 and adapter-only sync both reconstruct the HF expert order.
        for lora in (0, 4):
            torch.manual_seed(42)
            model = build_test_gpt_oss(
                dtype=torch.bfloat16,
                lora_rank=lora,
                lora_scope="tinker" if lora else None,
            )
            with torch.no_grad():
                for p in model.parameters():
                    if p.requires_grad:
                        p.normal_()
            expected = publish(model, sender=rank == 0)
            layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
            layout.configure_experts(model)
            _, optimizer = training_optimizer(
                model, torch.device("cpu"), 1e-3, parallelism=layout
            )
            torch.testing.assert_close(
                publish(model, sender=rank == 0), expected, rtol=0, atol=0
            )

        model.rounding_rng = SeedGenerator(10 + rank)
        model.rounding_rng.reserve(32 * (rank + 1))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        owned = set(model.expert_sharded_parameters())
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p, rank + 1 if p in owned else 1)
        optimizer.step()
        scheduler.step()
        backend = Namespace(
            save=root,
            load=root,
            ckpt_step=None,
            no_load_rng=False,
            no_load_optim=False,
        )
        actor = Namespace(
            args=Namespace(backend=backend, start_rollout_id=0),
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            global_step=5,
            micro_step=13,
        )
        expected = publish(model, sender=True)
        state = model.rounding_rng.state_dict()
        torch.manual_seed(500 + rank)
        rng = torch.get_rng_state()
        checkpoint.save(actor, 2)
        optimizer.step()
        optimizer.state.clear()
        scheduler.step()
        actor.global_step = actor.micro_step = 0
        model.rounding_rng.reserve(16)
        torch.manual_seed(17)
        with patch.object(torch.cuda, "synchronize"):
            checkpoint.load(actor)
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(
            publish(model, sender=True), expected, rtol=0, atol=0
        )
        assert model.rounding_rng.state_dict() == state
        assert (actor.global_step, actor.micro_step, actor.args.start_rollout_id) == (
            5,
            13,
            3,
        )
        assert scheduler.last_epoch == 1
        for p in owned:
            if p.requires_grad:
                assert optimizer.state[p]["step"].item() == 1
                torch.testing.assert_close(
                    optimizer.state[p]["exp_avg"], torch.full_like(p, (rank + 1) * 0.1)
                )
    finally:
        dist.destroy_process_group()


def test_miles_ep_publication_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    run_cpu_workers(_ep_round_trip, tmp_path)
