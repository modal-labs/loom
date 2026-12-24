from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from loom._testing import hf_state_dict, small_gpt_oss_config
from loom.models import build_model


def test_pretrained_python_api_uses_pinned_releases_for_bf16_and_packed() -> None:
    from loom.models.gpt_oss import GptOss, checkpoint

    base = GptOss(small_gpt_oss_config(), device="meta", dtype=torch.bfloat16)
    with (
        patch("huggingface_hub.snapshot_download", return_value="snapshot") as load,
        patch.object(checkpoint, "load_packed_snapshot", return_value=base),
        patch.object(checkpoint, "_dequantize_experts") as dequantize,
    ):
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
    dequantize.assert_called_once_with(model)

    with (
        patch("huggingface_hub.snapshot_download", return_value="snapshot") as fetch,
        patch.object(checkpoint, "load_packed_snapshot", return_value=base) as packed,
    ):
        model = build_model(
            "gpt-oss-120b",
            device="meta",
            lora_rank=2,
            weights="pretrained",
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


def test_bf16_checkpoint_roundtrip_with_stock_gpt_oss(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    from .model import GptOss

    torch.manual_seed(42)
    config = small_gpt_oss_config()
    config.sliding_window = 3
    loom = GptOss(config, device="meta", dtype=torch.bfloat16)
    stock = transformers.AutoModelForCausalLM.from_config(
        loom.backbone.config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    stock.save_pretrained(tmp_path)
    loom.load_safetensors(tmp_path, torch.device("cpu"))
    torch.testing.assert_close(hf_state_dict(loom), stock.state_dict(), rtol=0, atol=0)
    ids = torch.tensor([[12, 4, 3, 8]])
    positions = torch.tensor([[0, 4095, 4096, 131071]])
    x = loom.backbone.embed_tokens(ids)
    torch.testing.assert_close(
        loom.backbone.rotary_emb(x, positions),
        stock.model.rotary_emb(x, positions),
        atol=0,
        rtol=0,
    )
    actual = loom(ids)
    expected = stock(ids, use_cache=False).logits

    # Stock combines weighted experts in BF16. Loom accumulates them in FP32.
    def check_close(a: torch.Tensor, b: torch.Tensor, name: str) -> None:
        delta = (a.detach().float() - b.detach().float()).norm()
        scale = b.detach().float().norm()
        assert delta <= 0.02 * scale, (name, delta, scale)

    check_close(actual, expected, "logits")
    actual.float().mean().backward()
    expected.float().mean().backward()
    for name, param in stock.named_parameters():
        grad = loom.get_parameter(name).grad
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            assert loom.get_parameter(name).is_contiguous()
            assert grad is not None and grad.is_contiguous()
            grad = grad.mT
        assert grad is not None and param.grad is not None
        check_close(grad, param.grad, name)

    torch.optim.SGD(loom.parameters(), lr=0.5).step()
    stock.load_state_dict(hf_state_dict(loom), strict=True)
    torch.testing.assert_close(hf_state_dict(loom), stock.state_dict(), rtol=0, atol=0)
    check_close(loom(ids), stock(ids).logits, "updated logits")
