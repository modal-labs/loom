from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import FileSystemReader

from loom.train import training_optimizer


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_miles_ep1_checkpoint_uses_loom_training_state(tmp_path: Path) -> None:
    pytest.importorskip("miles")
    from loom_miles import checkpoint

    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1
    )
    try:
        model = torch.nn.Linear(2, 2, dtype=torch.bfloat16, bias=False)
        torch.nn.init.ones_(model.weight)
        _, optimizer = training_optimizer(model, torch.device("cpu"), 1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        backend = Namespace(
            save=tmp_path,
            load=tmp_path,
            ckpt_step=None,
            no_load_optim=False,
            no_load_rng=False,
        )
        actor = Namespace(
            args=Namespace(backend=backend, start_rollout_id=0),
            model=model,
            runner=Namespace(run_seed=17, micro_step=0),
            optimizer=optimizer,
            lr_scheduler=scheduler,
            global_step=0,
            micro_step=0,
        )
        checkpoint.save(actor, 0)
        assert not optimizer.state
        model(torch.ones(1, 2, dtype=model.weight.dtype)).sum().backward()
        optimizer.step()
        scheduler.step()
        actor.global_step = 1
        actor.micro_step = 3
        master = optimizer.state[model.weight]["master"].clone()
        assert torch.all(master < 1) and torch.all(model.weight == 1)
        checkpoint.save(actor, 1)
        metadata = FileSystemReader(tmp_path / "iter_0000002/loom").read_metadata()
        assert not any(k.startswith("rng.") for k in metadata.state_dict_metadata)

        optimizer.state.clear()
        scheduler.last_epoch = actor.micro_step = 0
        actor.runner.run_seed = 23
        torch.rand(1)
        rng = torch.get_rng_state()
        with patch.object(torch.cuda, "synchronize"):
            checkpoint.load(actor)
        assert actor.args.start_rollout_id == 2 and scheduler.last_epoch == 1
        assert (actor.runner.run_seed, actor.runner.micro_step) == (17, 3)
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(
            optimizer.state[model.weight]["master"], master, rtol=0, atol=0
        )

        backend.ckpt_step = 1
        backend.no_load_rng = backend.no_load_optim = True
        actor.runner.run_seed = 23
        torch.nn.init.zeros_(model.weight)
        with patch.object(torch.cuda, "synchronize"):
            checkpoint.load(actor)
        assert actor.args.start_rollout_id == 1 and scheduler.last_epoch == 0
        assert actor.global_step == actor.micro_step == 0
        assert actor.runner.run_seed == 23
        assert torch.all(model.weight == 1)
        torch.testing.assert_close(
            optimizer.state[model.weight]["master"], master, rtol=0, atol=0
        )
    finally:
        dist.destroy_process_group()
