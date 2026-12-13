from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from loom._testing import build_test_gpt_oss, small_gpt_oss_config
from loom.models import build_model


def test_pretrained_python_api_uses_pinned_releases_for_bf16_and_packed() -> None:
    transformers = pytest.importorskip("transformers")
    from loom.models.gpt_oss import checkpoint
    from loom.models.transformers import random_causal_lm

    base = random_causal_lm(small_gpt_oss_config(), "meta", torch.bfloat16)
    with patch.object(
        transformers.AutoModelForCausalLM, "from_pretrained", return_value=base
    ) as load:
        model = build_model("gpt-oss-20b", device="meta", weights="pretrained")
    assert (
        load.call_args.args
        == (model.base_model_name_or_path,)
        == ("openai/gpt-oss-20b",)
    )
    assert (
        load.call_args.kwargs["revision"]
        == model.base_model_revision
        == "6cee5e81ee83917806bbde320786a8fb61efebee"
    )
    assert load.call_args.kwargs["quantization_config"].dequantize

    with (
        patch("huggingface_hub.snapshot_download", return_value="snapshot") as fetch,
        patch.object(checkpoint, "load_packed_snapshot", return_value=base) as packed,
    ):
        model = build_model(
            "gpt-oss-120b",
            device="meta",
            lora_rank=2,
            weights="pretrained",
            expert_weights="mxfp4",
        )
    assert (
        fetch.call_args.args
        == (model.base_model_name_or_path,)
        == ("openai/gpt-oss-120b",)
    )
    assert (
        fetch.call_args.kwargs["revision"]
        == model.base_model_revision
        == "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
    )
    packed.assert_called_once_with("snapshot", torch.device("meta"), expert_range=None)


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
