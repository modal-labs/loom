from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from loom import LoRAConfig
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.models.gpt_oss import GptOss
from loom.parallelism import Parallelism
from loom.train import training_optimizer


@pytest.mark.parametrize("slots,live", [(1, False), (1, True), (2, True)])
@pytest.mark.parametrize("shared", [True, False])
def test_miles_rollout_buckets(slots: int, live: bool, shared: bool) -> None:
    miles = pytest.importorskip(
        "miles.backends.training_utils.weight_update.hf_weight_iterator"
    )
    from miles.backends.training_utils.weight_update import updater
    from miles.utils.lora.utils import AdapterSpec

    from loom_miles.weights import build_weight_updater

    configs = (LoRAConfig(4, alpha=3), LoRAConfig(8, alpha=5))[:slots]
    model = build_test_gpt_oss(
        dtype=torch.bfloat16, lora_adapters=configs, experts_shared_outer_loras=shared
    )
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_()
    args = Namespace(
        update_weight_buffer_size=4096,
        sglang_experts_shared_outer_loras=shared,
        sglang=Namespace(base_args={"attn_dp_size": 1}),
        model_name="gpt_oss",
        lora_train_only=False,
        lora_dropout=0.0,
        lora_adapter_targets=["all"],
        lora_rank=configs[0].rank,
        lora_alpha=configs[0].alpha,
    )
    protocol = Namespace(
        required_placement=miles.WeightUpdatePlacement(gather_pp=True),
        supports_lora=True,
        use_weight_update_session=live,
    )
    with (
        patch.object(updater, "get_weight_transfer_protocol", return_value=protocol),
        patch("loom_miles.weights.get_parallel_state"),
        patch.object(updater, "register_lora_adapter") as register,
    ):
        driver = build_weight_updater(
            args, model, Namespace(quantization_config={"quant_method": "mxfp4"})
        )
        adapters = driver._get_updated_adapters()
        if live:
            driver._register_new_lora_adapters([], adapters)
    registrations = {
        call.kwargs["lora_name"]: call.kwargs["lora_config"]
        for call in register.call_args_list
    }
    if live:
        assert len(registrations) == slots
        for name, config in zip(("miles_lora", "miles_lora_1"), configs):
            assert (
                registrations[name]["r"]
                == registrations[name]["lora_alpha"]
                == config.rank
            )
    iterator = driver._hf_weight_iterator
    with pytest.raises(ValueError, match="Full weight updates"):
        list(iterator.iter_hf_weights(None))
    if slots > 1:
        with pytest.raises(ValueError, match="slot"):
            iterator.materialize_adapter(None)
        with pytest.raises(ValueError, match="rank"):
            iterator.materialize_adapter(AdapterSpec(slot=1, rank=4, alpha=4))
    assert not list(
        iterator.iter_hf_weights(
            None, include_base=False, adapters=adapters, materialize=False
        )
    )
    buckets = iterator.iter_hf_weights(None, include_base=False, adapters=adapters)
    weights = dict(item for bucket in buckets for item in bucket)
    expected = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lora_name = "miles_lora_1" if ".extra_adapters." in name else "miles_lora"
        name = name.replace(".extra_adapters.0.", ".")
        value = p.detach()
        if ".expert_lora." in name:
            bank, attr = name.split(".expert_lora.")
            proj, factor = attr.split("_")
            name = f"{bank}.{proj}_proj.lora_{factor}.weight"
            if shared and attr in ("gate_A", "up_A", "down_B"):
                value = value.unsqueeze(0)
            else:
                assert value.size(0) == model.backbone.config.num_local_experts
        if not live and name.endswith(".lora_B.weight"):
            value = value / configs[0].scale
        expected[f"{lora_name}:{name}"] = value.bfloat16()
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
    args.sglang.base_args["experts_shared_outer_loras"] = not shared
    args.sglang.actor_value = args.sglang.base_args.__getitem__
    with pytest.raises(ValueError, match="same expert LoRA layout"):
        iterator.materialize_adapter(adapters[0][1])


@reference_ep()
def _ep_round_trip(rank: int, root: Path) -> None:
    from miles.backends.training_utils.weight_update.hf_weight_iterator import (
        WeightUpdatePlacement,
    )
    from miles.utils.lora.utils import AdapterSpec

    from loom.kernels.rounding_rng import SeedGenerator
    from loom_miles import checkpoint
    from loom_miles.weights import LoomWeightIterator

    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2
    )
    try:

        def publish(model: GptOss, *, sender: bool) -> dict:
            iterator = LoomWeightIterator.build(
                Namespace(update_weight_buffer_size=4096),
                model,
                required_placement=WeightUpdatePlacement(gather_pp=True),
                model_name="gpt_oss",
                quantization_config=None,
            )
            if model.num_adapters:
                return {
                    slot: iterator.materialize_adapter(
                        AdapterSpec(slot, config.rank, config.rank), materialize=sender
                    )
                    for slot, config in enumerate(model.lora_adapters)
                    if config is not None
                }
            return dict(
                item
                for bucket in iterator.iter_hf_weights(None, materialize=sender)
                for item in bucket
            )

        # Full BF16 and adapter-only sync both reconstruct the HF expert order.
        adapters = (LoRAConfig(4), LoRAConfig(8))
        for configs, shared in ((None, True), (adapters, True), (adapters, False)):
            torch.manual_seed(42)
            model = build_test_gpt_oss(
                dtype=torch.bfloat16,
                lora_adapters=configs,
                experts_shared_outer_loras=shared,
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
