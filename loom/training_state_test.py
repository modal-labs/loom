from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from loom.engine import Microbatch, train_step
from loom.models import build_model
from loom.training_state import TrainingState


@pytest.mark.parametrize("name", ["tiny-moe", "gpt-oss-tiny"])
def test_dcp_restores_weights_adamw_and_next_update(tmp_path: Path, name: str) -> None:
    if name == "gpt-oss-tiny":
        pytest.importorskip("transformers")
    torch.manual_seed(88)
    batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]))]

    def new_state() -> TrainingState:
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


@pytest.mark.parametrize("active", [(), (0, 0, 2)])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_dcp_restores_lazy_adamw_slots(
    tmp_path: Path, active: tuple[int, ...], device: str
) -> None:
    torch.manual_seed(42)

    def new_state() -> TrainingState:
        model = build_model("tiny-dense", lora_rank=2, num_adapters=3).to(device)
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=0.01,
            amsgrad=True,
            fused=device == "cuda",
        )
        return TrainingState(model, opt)

    def update(state: TrainingState, slot: int) -> None:
        batch = Microbatch(
            torch.tensor([[1, 2, 3, 4]], device=device),
            adapter_slots=torch.tensor([slot], device=device),
        )
        train_step(state.model, state.optimizer, [batch])
        state.step += 1

    def moments(state: TrainingState) -> dict:
        return {
            name: {k: v.clone() for k, v in state.optimizer.state[p].items()}
            for name, p in state.model.named_parameters()
            if p in state.optimizer.state
        }

    original = new_state()
    for slot in active:
        update(original, slot)
    expected = moments(original)
    assert not any("extra_adapters.0." in name for name in expected)
    assert {int(v["step"]) for v in expected.values()} == ({1, 2} if active else set())
    for name, entry in original.state_dict()["optimizer"]["state"].items():
        if name not in expected:
            assert entry["step"].item() == -1
            assert all(t.device.type == "cpu" for t in entry.values())
    dcp.save({"train": original}, checkpoint_id=tmp_path)
    torch.testing.assert_close(moments(original), expected, rtol=0, atol=0)
    restored = new_state()
    assert not restored.optimizer.state
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    assert restored.step == len(active)
    torch.testing.assert_close(moments(restored), expected, rtol=0, atol=0)
    # The first update to the previously idle slot must start at step 1.
    for state in (original, restored):
        update(state, 1)
        assert {
            int(v["step"])
            for n, v in moments(state).items()
            if "extra_adapters.0." in n
        } == {1}
    torch.testing.assert_close(
        original.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(moments(original), moments(restored), rtol=0, atol=0)
    # Restoring over a training run must also discard a previously live slot.
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    torch.testing.assert_close(moments(restored), expected, rtol=0, atol=0)


def test_dcp_restores_legacy_partial_adamw_into_fresh_target(tmp_path: Path) -> None:
    from torch.distributed.checkpoint.state_dict import get_state_dict

    def new_state() -> TrainingState:
        model = build_model("tiny-dense", lora_rank=2, num_adapters=2)
        return TrainingState(
            model, torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        )

    source = new_state()
    batch = Microbatch(torch.tensor([[1, 2, 3]]), adapter_slots=torch.tensor([1]))
    train_step(source.model, source.optimizer, [batch])
    model, optimizer = get_state_dict(source.model, source.optimizer)
    dcp.save(
        {"train": {"model": model, "optimizer": optimizer, "step": 1}},
        checkpoint_id=tmp_path,
    )
    restored = new_state()
    dcp.load(
        {"train": restored},
        checkpoint_id=tmp_path,
        planner=dcp.DefaultLoadPlanner(allow_partial_load=True),
    )
    assert restored.step == 1
    torch.testing.assert_close(
        source.optimizer.state_dict(), restored.optimizer.state_dict(), rtol=0, atol=0
    )


def _rounding_resume(rank: int, store: str, checkpoint: str) -> None:
    import torch.distributed as dist

    from loom import SeedGenerator

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:

        def state(seed: int) -> TrainingState:
            model = torch.nn.Linear(2, 2)
            optim = torch.optim.AdamW(model.parameters())
            model(torch.ones(1, 2)).sum().backward()
            optim.step()
            return TrainingState(
                model, optim, rounding_rng=SeedGenerator(seed, device="cpu")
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


def test_dcp_restores_distinct_rank_rounding_cursors(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _rounding_resume,
        args=(str(tmp_path / "store"), str(tmp_path / "ckpt")),
        nprocs=2,
    )
