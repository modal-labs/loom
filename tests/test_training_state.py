import pytest
import torch
import torch.distributed.checkpoint as dcp

from loom.engine import Microbatch, train_step
from loom.models import build_model
from loom.training_state import TrainingState


@pytest.mark.parametrize("name", ["tiny-moe", "gpt-oss-tiny"])
def test_dcp_restores_weights_adamw_and_next_update(tmp_path, name):
    if name == "gpt-oss-tiny":
        pytest.importorskip("transformers")
    torch.manual_seed(88)
    batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]))]

    def new_state():
        model = build_model(name, lora_rank=2)
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=0.01
        )
        return TrainingState(model, opt)

    original = new_state()
    train_step(original.model, original.optimizer, batch)
    original.step += 1
    dcp.save({"train": original}, checkpoint_id=tmp_path)
    restored = new_state()
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    assert original.step == restored.step == 1
    for state in (original, restored):
        train_step(state.model, state.optimizer, batch)
    torch.testing.assert_close(
        original.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0
    )


def _rounding_resume(rank, store, checkpoint):
    import torch.distributed as dist
    from loom.kernels.rounding_rng import RoundingGenerator

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:

        def state(seed):
            model = torch.nn.Linear(2, 2)
            optim = torch.optim.AdamW(model.parameters())
            model(torch.ones(1, 2)).sum().backward()
            optim.step()
            return TrainingState(
                model, optim, rounding_rng=RoundingGenerator(seed, device="cpu")
            )

        original = state(9 + rank)
        original.rounding_rng.reserve(19 + 11 * rank)
        dcp.save({"train": original}, checkpoint_id=checkpoint)
        expected = original.rounding_rng.reserve(7).uniform()
        restored = state(0)
        dcp.load({"train": restored}, checkpoint_id=checkpoint)
        torch.testing.assert_close(
            restored.rounding_rng.reserve(7).uniform(), expected, atol=0, rtol=0
        )
    finally:
        dist.destroy_process_group()


def test_dcp_restores_distinct_rank_rounding_cursors(tmp_path):
    torch.multiprocessing.spawn(
        _rounding_resume,
        args=(str(tmp_path / "store"), str(tmp_path / "ckpt")),
        nprocs=2,
    )
