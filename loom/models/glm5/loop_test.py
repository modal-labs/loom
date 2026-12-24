from __future__ import annotations

import pytest
import torch

from loom.engine import Microbatch, _validate_inputs
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.layers.mla import MLA, _second_bank_indices
from loom.models import build_model
from loom.multimodal import ImageFeatures

from .checkpoint import PRESETS
from .model import DampGate, Glm5


def test_image_batch_rejected_before_decoder_collectives() -> None:
    model = build_model("glm-5.4", device="meta", lora_rank=8)
    ids = torch.tensor([1, 154854, 2])
    image = ImageFeatures.from_tokens(ids, torch.ones(1, 6144), 154854)
    batch = Microbatch(ids[None], images=(image,))
    with pytest.raises(ValueError, match="Image features"):
        _validate_inputs(model, [batch], None)


def test_loop_checkpoint_and_execution() -> None:
    model = build_model("glm-5.4", device="meta", lora_rank=32, num_adapters=4)
    assert isinstance(model, Glm5)
    assert len(model.decoder_layers()) == 78
    assert len(model.backbone.loop_damp_gates) == 2
    assert len(model.expert_banks()) == 75
    paths = dict(model.named_parameters())
    assert "model.language_model.loop_damp_gates.0.weight" in paths
    assert not model.backbone.loop_damp_gates[1].weight.requires_grad
    assert model.base_model_name_or_path == "zai-org/GLM-5.4"
    sources = [
        i
        for i, layer in enumerate(model.decoder_layers())
        if isinstance(layer.self_attn, MLA) and layer.self_attn.indexer is not None
    ]
    assert sources == [0, 1, *range(2, 78, 4)]
    assert PRESETS["glm-5.4"].config().index_fp8
    assert not PRESETS["glm-5.3"].config().index_fp8
    adapter = LoRAConfig(rank=32)
    short, long = 127, 2051
    both = model.flop_count(FlopBatch(lengths=(short, long), lora=adapter))
    assert both == model.flop_count(
        FlopBatch(lengths=(short,), lora=adapter)
    ) + model.flop_count(FlopBatch(lengths=(long,), lora=adapter))
    assert both.backward_weight > 0


@pytest.mark.parametrize(
    ("runs", "zigzag", "expected"),
    [
        (
            ((2, 2), (3, 3)),
            False,
            [[-1, -1, 5], [-1, 5, 6], [-1, -1, 7], [-1, 7, 8], [7, 8, 9]],
        ),
        (((2, 4), (1, 1)), False, [[5, 6, 7], [6, 7, 8], [-1, -1, 9]]),
        (
            ((1, 2), (1, 3), (2, 4), (2, 6)),
            True,
            [
                [-1, 9, 10],
                [9, 10, 11],
                [12, 13, 14],
                [13, 14, 15],
                [14, 15, 16],
                [15, 16, 17],
            ],
        ),
    ],
)
def test_second_pass_window(
    runs: tuple[tuple[int, int], ...], zigzag: bool, expected: list[list[int]]
) -> None:
    indices = _second_bank_indices(runs, zigzag, 3, torch.device("cpu"))
    torch.testing.assert_close(indices, torch.tensor(expected, dtype=torch.int32))


@pytest.mark.gpu(sm=(100, 103))
def test_damp_gate_packing_and_gradient() -> None:
    torch.manual_seed(54)
    gate = DampGate(6144, 1, device="cuda", dtype=torch.bfloat16)
    x = (torch.randn((1, 257, 6144), device="cuda") * 0.01).bfloat16().requires_grad_()
    scores = gate(x)
    for n in (1, 8, 15, 16, 17, 128):
        assert torch.equal(gate(x[:, :n]), scores[:, :n])
    expected = torch.nn.functional.linear(
        torch.nn.functional.rms_norm(x.float(), (6144,)),
        gate.weight.float(),
        gate.bias.float(),
    )
    torch.testing.assert_close(scores.float(), expected, atol=0.006, rtol=0.006)
    (dx,) = torch.autograd.grad(scores.sigmoid().sum(), x)
    (ref,) = torch.autograd.grad(expected.sigmoid().sum(), x)
    assert (dx.float() - ref.float()).norm() < 0.01 * ref.float().norm()
