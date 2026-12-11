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
