from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from loom._testing import hf_state_dict, random_hf_model, small_gpt_oss_config
from loom.models import build_model


@pytest.mark.parametrize(
    "name,rank,revision",
    [
        ("gpt-oss-20b", 0, "6cee5e81ee83917806bbde320786a8fb61efebee"),
        ("gpt-oss-120b", 2, "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
    ],
)
def test_pretrained_python_api_uses_pinned_releases_for_bf16_and_packed(
    name: str, rank: int, revision: str
) -> None:
    from . import loader
    from .model import GptOss

    base = GptOss(small_gpt_oss_config(), device="meta", dtype=torch.bfloat16)
    with (
        patch("huggingface_hub.snapshot_download", return_value="snapshot") as fetch,
        patch.object(loader, "load_packed_snapshot", return_value=base) as packed,
        patch.object(loader, "_dequantize_experts") as dequantize,
    ):
        model = build_model(name, device="meta", lora_rank=rank, weights="pretrained")
    assert (
        fetch.call_args.args == (model.base_model_name_or_path,) == (f"openai/{name}",)
    )
    assert fetch.call_args.kwargs["revision"] == model.base_model_revision == revision
    packed.assert_called_once_with("snapshot", torch.device("meta"), expert_range=None)
    if rank:
        dequantize.assert_not_called()
    else:
        dequantize.assert_called_once_with(model)


def test_bf16_checkpoint_roundtrip_with_stock_gpt_oss(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from .model import GptOss

    torch.manual_seed(42)
    config = small_gpt_oss_config()
    config.sliding_window = 3
    loom = GptOss(config, device="meta", dtype=torch.bfloat16)
    stock = random_hf_model(loom.backbone.config, "cpu", torch.bfloat16)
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
