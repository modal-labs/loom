from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom.layers import linear
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.models import build_model
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.parallelism import ContextShard


@pytest.mark.parametrize(
    ("name", "device"),
    [("tiny-dense", "cpu"), ("tiny-dense", "cuda"), ("gpt-oss-tiny", "cuda")],
)
def test_cp_model_stacks_routed_qkv_when_eligible(
    name: str, device: str, tmp_path: Path
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA BF16 attention required")
    torch.manual_seed(381)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = build_model(
        name,
        device=device,
        dtype=dtype,
        lora_rank=8,
        num_adapters=2,
        lora_scope="tinker",
    )
    model.configure_context_parallel("torch")
    if name == "gpt-oss-tiny":
        configure_gpt_oss_training(model, attention="eager", fuse_dense=True)
        attention = model.backbone.layers[0].self_attn
    else:
        attention = model.layers[0].attn
    with torch.no_grad():
        for key, value in attention.named_parameters():
            if key.endswith("lora_B.weight"):
                value.normal_(std=0.05)

    x = torch.randn(
        1, 32, attention.q_proj.in_features, device=device, dtype=dtype
    ).requires_grad_()
    probe = torch.randn_like(x)
    slots = torch.arange(32, device=device).view(1, -1) // 16
    routing = AdapterRouting.from_tokens(slots, slots, 2)
    pos = torch.arange(32, device=device).view(1, -1)
    params = tuple(p for p in attention.parameters() if p.requires_grad)
    dist.init_process_group(
        "gloo", rank=0, world_size=1, init_method=(tmp_path / "init").as_uri()
    )
    try:
        shard = ContextShard(dist.group.WORLD, pos, None, 0, 32)

        def run() -> tuple[Tensor, ...]:
            with use_adapter_routing(routing):
                if name == "gpt-oss-tiny":
                    y, _ = attention(
                        x,
                        position_embeddings=model.backbone.rotary_emb(x, pos),
                        loom_context_parallel=shard,
                        loom_attention_backend="torch",
                    )
                else:
                    y = attention(x, context_parallel=shard)
            return (y.detach(), *torch.autograd.grad(y, (x, *params), probe))

        with patch.object(linear, "adapter_range", wraps=linear.adapter_range) as spans:
            actual = run()
            assert spans.call_args_list.count(call("qkv.A")) == (
                2 if device == "cuda" else 0
            )
            spans.reset_mock()
            # A hook on any one of the projections must restore nn.Module.__call__.
            hook = Mock(return_value=None)
            with attention.q_proj.register_forward_hook(hook):
                reference = run()
            hook.assert_called_once()
            assert call("qkv.A") not in spans.call_args_list
        for got, want in zip(actual, reference, strict=True):
            rel_error = (
                got.float() - want.float()
            ).norm() / want.float().norm().clamp_min(1e-8)
            assert rel_error.item() < (0.025 if device == "cuda" else 1e-6)
    finally:
        dist.destroy_process_group()
