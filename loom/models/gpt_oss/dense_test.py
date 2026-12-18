from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import pytest
import torch

from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss import GptOss, configure_gpt_oss_training

if TYPE_CHECKING:
    from transformers import PreTrainedModel


@pytest.mark.gpu(sm_min=90)
def test_split_half_rotary_matches_bf16_forward_and_backward() -> None:
    from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb

    from loom.kernels.attention.rotary import rotary

    torch.manual_seed(117)
    # Exercise strided rotation tables as well as contiguous ones.
    angles = torch.randn(2, 32, 257, device="cuda").transpose(1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    q, k = (
        torch.randn(
            2, 257, heads, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for heads in (64, 8)
    )
    grads = (torch.randn_like(q), torch.randn_like(k))
    expected = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    observed = rotary(q, k, cos, sin)
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(observed, (q, k), grads),
        torch.autograd.grad(expected, (q, k), grads),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=90))]
)
def test_replay_normalized_lora_inputs(device: str) -> None:
    from transformers import GptOssConfig

    from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
    from loom.layers.linear import (
        LoRALinear,
        project_attention_qkv,
        replay_lora_inputs,
    )
    from loom.layers.moe import _project_source

    from .dense import RMSNorm

    torch.manual_seed(48)
    routing = None
    adapters = 1
    if device == "cuda":
        adapters = 2
        slots = torch.arange(22, device=device).div(11, rounding_mode="floor")
        routing = AdapterRouting.from_tokens(slots, slots, adapters)
    with torch.device(device):
        norm = RMSNorm(GptOssConfig(hidden_size=16), torch.bfloat16).requires_grad_(
            False
        )
        x = torch.randn(2, 11, 16, dtype=torch.bfloat16, requires_grad=True)
        q_proj, k_proj, v_proj = (
            LoRALinear(
                torch.nn.Linear(16, 16).bfloat16().requires_grad_(False),
                3,
                num_adapters=adapters,
            )
            for _ in range(3)
        )
        gate, up = (torch.randn(3, 16, requires_grad=True) for _ in range(2))
    qkv = q_proj, k_proj, v_proj
    for layer in qkv:
        for i in range(adapters):
            torch.nn.init.normal_(layer.adapter_for_slot(i).lora_B.weight)
    params = [
        x,
        gate,
        up,
        *(p for layer in qkv for p in layer.parameters() if p.requires_grad),
    ]

    def run(replay: bool) -> tuple[torch.Tensor, ...]:
        saved: set[int] = set()

        def pack(t: torch.Tensor) -> torch.Tensor:
            saved.add(t.data_ptr())
            return t.detach()

        with (
            torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
            replay_lora_inputs() if replay else nullcontext(),
        ):
            attn = norm(x)
            with use_adapter_routing(routing):
                q, k, v = project_attention_qkv(attn, qkv)
            residual = x + q + k + v
            mlp = norm(residual)
            out = _project_source(mlp.flatten(0, 1), (gate, gate, up, up, gate, up))
        for t in (attn, mlp):
            assert (t.data_ptr() in saved) == (not replay)
        if replay:
            assert {x.data_ptr(), residual.data_ptr()} <= saved
        return out, *torch.autograd.grad(out.float().square().sum(), params)

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def compare_dense() -> dict[str, float]:
    from transformers import GptOssConfig

    from loom._testing import hf_lora_reference
    from loom.layers.head import chunked_target_logprobs

    torch.manual_seed(47)
    config = GptOssConfig(
        hidden_size=256,
        intermediate_size=256,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        eos_token_id=None,
        pad_token_id=None,
        use_cache=False,
    )
    fused = GptOss(config, device="cuda", dtype=torch.bfloat16)
    fused.attach_adapters((LoRAConfig(8, train_mlp=False, train_unembed=False),))
    with torch.no_grad():
        for name, p in fused.named_parameters():
            if ".lora_B.weight" in name:
                p.normal_(std=0.01)
            if "norm.weight" in name:
                p.normal_(mean=1, std=0.1)
        # Keep routing continuous when comparing FA4 against eager BF16 attention.
        for layer in fused.decoder_layers():
            layer.mlp.router.bias[:2].add_(3)
    eager = hf_lora_reference(fused)
    configure_gpt_oss_training(fused, activation_checkpointing=None)
    ids = torch.randint(512, (1, 513), device="cuda")

    def run(
        model: GptOss | PreTrainedModel,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        routes = []

        def observe(
            router: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
            outputs: tuple[torch.Tensor, ...],
        ) -> None:
            routes.append(outputs[-1].detach().sort(dim=-1).values)

        hooks = [
            layer.mlp.router.register_forward_hook(observe)
            for layer in model.model.layers
        ]
        try:
            if isinstance(model, GptOss):
                values = model(ids, head_chunk_size=128)
            else:
                hidden = model.model(ids).last_hidden_state
                values = chunked_target_logprobs(hidden, model.lm_head, ids, 128)
            values.mean().backward()
        finally:
            for h in hooks:
                h.remove()
        gradients = []
        for _, p in sorted(model.named_parameters()):
            if p.requires_grad:
                assert p.grad is not None
                gradients.append(p.grad.detach())
        return values.detach(), gradients, torch.stack(routes)

    wanted, ref_grads, ref_routes = run(eager)
    actual, grads, routes = run(fused)
    error = (actual - wanted).abs()
    grad_errors = [
        ((a - b).norm() / b.norm()).item()
        for a, b in zip(grads, ref_grads, strict=True)
    ]
    return {
        "max_logprob_abs": error.max().item(),
        "logprob_relative_l2": (error.norm() / wanted.norm()).item(),
        "route_sets_changed": (ref_routes != routes).any(dim=-1).sum().item(),
        "max_lora_grad_relative_l2": max(grad_errors),
    }


@pytest.mark.gpu(sm_min=90)
def test_fused_gpt_oss_dense_parity() -> None:
    pytest.importorskip("transformers")
    result = compare_dense()
    assert result["logprob_relative_l2"] < 0.001
    assert result["max_lora_grad_relative_l2"] < 0.05
    assert result["route_sets_changed"] == 0


@pytest.mark.gpu(sm_min=90)
def test_quack_rmsnorm_matches_gpt_oss_gradients() -> None:
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm

    from .dense import RMSNorm

    torch.manual_seed(481)
    config = GptOssConfig(hidden_size=2880)
    native = RMSNorm(config, torch.bfloat16).cuda()
    torch.nn.init.normal_(native.weight, mean=1, std=0.1)
    ref = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps).bfloat16().cuda()
    ref.load_state_dict(native.state_dict())
    x = torch.randn(
        2, 257, 2880, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    dy = torch.randn_like(x)

    def evaluate(norm: torch.nn.Module) -> tuple[torch.Tensor, ...]:
        out = norm(x)
        return out, *torch.autograd.grad(out, (x, norm.get_parameter("weight")), dy)

    for actual, expected in zip(evaluate(native), evaluate(ref), strict=True):
        assert (
            actual.float() - expected.float()
        ).norm() / expected.float().norm() < 0.005
