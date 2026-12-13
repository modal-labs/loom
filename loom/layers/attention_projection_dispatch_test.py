from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom._testing import build_test_gpt_oss
from loom.kernels.attention._testing import reference_attention
from loom.layers import linear
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.parallelism import ContextShard


@pytest.mark.gpu
@reference_attention()
def test_cp_model_stacks_routed_qkv_when_eligible(tmp_path: Path) -> None:
    torch.manual_seed(381)
    model = build_test_gpt_oss(
        device="cuda",
        dtype=torch.bfloat16,
        lora_rank=8,
        num_adapters=2,
        lora_scope="tinker",
    )
    configure_gpt_oss_training(model, attention="eager", fuse_dense=True)
    model.configure_context_parallel()
    attention = model.backbone.layers[0].self_attn
    with torch.no_grad():
        for key, value in attention.named_parameters():
            if key.endswith("lora_B.weight"):
                value.normal_(std=0.05)

    x = torch.randn(
        1, 32, attention.q_proj.in_features, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    probe = torch.randn_like(x)
    pos = torch.arange(32, device="cuda").view(1, -1)
    slots = pos // 16
    routing = AdapterRouting.from_tokens(slots, slots, 2)
    params = tuple(p for p in attention.parameters() if p.requires_grad)
    dist.init_process_group(
        "gloo", rank=0, world_size=1, init_method=(tmp_path / "init").as_uri()
    )
    try:
        assert dist.group.WORLD is not None
        shard = ContextShard(dist.group.WORLD, pos, None, 0, 32)

        def run() -> tuple[Tensor, ...]:
            with use_adapter_routing(routing):
                y, _ = attention(
                    x,
                    position_embeddings=model.backbone.rotary_emb(x, pos),
                    loom_context_parallel=shard,
                )
            return (y.detach(), *torch.autograd.grad(y, (x, *params), probe))

        with patch.object(linear, "adapter_range", wraps=linear.adapter_range) as spans:
            actual = run()
            assert spans.call_args_list.count(call("qkv.A")) == 2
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
            assert rel_error.item() < 0.025
    finally:
        dist.destroy_process_group()
