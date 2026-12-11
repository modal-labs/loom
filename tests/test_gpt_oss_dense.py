from copy import deepcopy

import torch

from loom.hf_models import TransformersLM, configure_gpt_oss_training
from loom.layers import attach_lora


def compare_dense(attention):
    from transformers import AutoModelForCausalLM, GptOssConfig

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
    with torch.device("cuda"):
        hf = AutoModelForCausalLM.from_config(
            config, attn_implementation="eager", dtype=torch.bfloat16
        )
    eager = TransformersLM(hf, 8).train()
    attach_lora(eager, 8)
    with torch.no_grad():
        for name, p in eager.named_parameters():
            if ".lora_B.weight" in name:
                p.normal_(std=0.01)
    fused = deepcopy(eager)
    configure_gpt_oss_training(eager, attention=attention, checkpoint_layers=False)
    configure_gpt_oss_training(
        fused, attention=attention, checkpoint_layers=False, fuse_dense=True
    )
    assert eager.state_dict().keys() == fused.state_dict().keys()
    ids = torch.randint(512, (1, 513), device="cuda")

    def run(model):
        routes = []

        def observe(router, inputs, outputs):
            routes.append(outputs[1].detach().sort(dim=-1).values)

        hooks = [
            layer.mlp.router.register_forward_hook(observe)
            for layer in model.backbone.layers
        ]
        try:
            values = model(ids, head_chunk_size=128)
            values.mean().backward()
        finally:
            for h in hooks:
                h.remove()
        return (
            values.detach(),
            [p.grad.detach() for p in model.parameters() if p.requires_grad],
            torch.stack(routes),
        )

    wanted, ref_grads, ref_routes = run(eager)
    actual, grads, routes = run(fused)
    error = (actual - wanted).abs()
    grad_errors = [
        ((a - b).norm() / b.norm()).item()
        for a, b in zip(grads, ref_grads, strict=True)
    ]
    configure_gpt_oss_training(
        fused, attention=attention, checkpoint_layers=False, fuse_dense=False
    )
    assert all(not hasattr(m, "_loom_original_forward") for m in fused.modules())
    with torch.no_grad():
        restored = fused(ids, head_chunk_size=128)
    return {
        "max_logprob_abs": error.max().item(),
        "logprob_relative_l2": (error.norm() / wanted.norm()).item(),
        "route_sets_changed": (ref_routes != routes).any(dim=-1).sum().item(),
        "max_lora_grad_relative_l2": max(grad_errors),
        "all_lora_grad_relative_l2": grad_errors,
        "restored_max_logprob_abs": (restored - wanted).abs().max().item(),
    }


def test_fused_gpt_oss_dense_parity():
    import pytest

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires Hopper or newer")
    pytest.importorskip("transformers")
    result = compare_dense("eager")
    assert result["logprob_relative_l2"] < 0.001
    assert result["max_lora_grad_relative_l2"] < 0.05
    assert result["restored_max_logprob_abs"] == 0
