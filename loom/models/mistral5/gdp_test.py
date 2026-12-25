from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import Tensor

from loom.engine import PackedDocuments, _deterministic_training
from loom.layers.context import TokenLayout
from loom.layers.linear import LoRALinear

from .checkpoint import Mistral5Config
from .gdp import GatedDeltaProduct


@pytest.mark.gpu(sm_min=90)
@_deterministic_training()
def test_packed_gdp() -> None:
    torch.manual_seed(812)
    config = Mistral5Config(hidden_size=128, gdp_heads=2, decay_lower_bound=-20.0)
    layer = GatedDeltaProduct(config).requires_grad_(False)
    layer.decay.A_log.copy_(torch.tensor([4.0, -4.0]))
    layer.o_norm.weight.uniform_(0.5, 1.5)
    for name in ("wq", "wk", "wv", "wo_gate", "wo"):
        adapter = LoRALinear(getattr(layer, name), rank=16)
        torch.nn.init.normal_(adapter.lora_B.weight, std=0.02)
        setattr(layer, name, adapter)
    layer.bfloat16()
    docs = (4, 128, 132)
    x = torch.randn(1, sum(docs), 128, dtype=torch.bfloat16)
    dy = torch.randn_like(x.float()).bfloat16()

    def run(model: GatedDeltaProduct, rows: Tensor) -> tuple[Tensor, ...]:
        packed = PackedDocuments.from_lengths(docs, rows.device)
        y = model(rows.requires_grad_(), TokenLayout(packed))
        params = [p for p in model.parameters() if p.requires_grad]
        return y, *torch.autograd.grad(y, (rows, *params), dy.to(y))

    expected = run(deepcopy(layer).float(), x.float())
    actual = run(layer.cuda(), x.cuda())
    for got, ref in zip(actual, expected, strict=True):
        assert (got.float().cpu() - ref).norm() < 0.05 * ref.norm()
    layer.checkpoint_preactivations = True
    torch.testing.assert_close(run(layer, x.cuda()), actual, atol=0, rtol=0)
