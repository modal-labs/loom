from __future__ import annotations

from pathlib import Path

import pytest
import torch

from loom._testing import build_test_gpt_oss, small_gpt_oss_config
from loom.models import build_model


def test_pretrained_python_api_preserves_bf16_default_and_forwards_packed_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformers = pytest.importorskip("transformers")
    from loom.models.gpt_oss import checkpoint

    formats = []

    def load_small_model(
        device: torch.device | str, dtype: torch.dtype, *, expert_weights: str
    ) -> torch.nn.Module:
        formats.append(expert_weights)
        with torch.device(device):
            return transformers.AutoModelForCausalLM.from_config(
                small_gpt_oss_config(), dtype=dtype
            )

    monkeypatch.setattr(checkpoint, "load_pretrained", load_small_model)
    for expert_weights in (None, "mxfp4"):
        build_model(
            "gpt-oss-20b",
            device="meta",
            dtype=torch.bfloat16,
            lora_rank=2,
            weights="pretrained",
            expert_weights=expert_weights,
        )
    assert formats == ["bf16", "mxfp4"]


def test_bf16_pytorch_checkpoint_roundtrip_with_stock_gpt_oss(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    loom = build_test_gpt_oss(dtype=torch.bfloat16)
    stock = transformers.AutoModelForCausalLM.from_config(
        loom.backbone.config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    path = tmp_path / "model.pt"
    torch.save(stock.state_dict(), path)
    loom.load_state_dict(torch.load(path, weights_only=True), strict=True)
    assert set(loom.state_dict()) == set(stock.state_dict())
    ids = torch.tensor([[12, 4, 3, 8]])
    actual = loom(ids)
    expected = stock(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().mean().backward()
    expected.float().mean().backward()
    for name, param in stock.named_parameters():
        torch.testing.assert_close(
            loom.get_parameter(name).grad, param.grad, rtol=0, atol=0
        )

    torch.optim.SGD(loom.parameters(), lr=0.5).step()
    torch.save(loom.state_dict(), path)
    stock.load_state_dict(torch.load(path, weights_only=True), strict=True)
    torch.testing.assert_close(loom(ids), stock(ids).logits, rtol=0, atol=0)
