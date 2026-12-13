from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from loom._testing import build_miles_test_model, small_gpt_oss_config
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models.transformers import random_hf_model
from loom_miles.model import build_model, policy_tflops


def test_miles_gpt_oss_checkpoints_and_trainable_targets(tmp_path: Path) -> None:
    device = torch.device("cpu")
    config = small_gpt_oss_config()
    policy = random_hf_model(config, device, torch.bfloat16)
    policy.save_pretrained(tmp_path / "policy")
    ref = random_hf_model(config, device, torch.bfloat16)
    ref.save_pretrained(tmp_path / "reference")
    args = Namespace(
        hf_checkpoint=tmp_path / "policy",
        ref_load=tmp_path / "reference",
        lora_adapter_path=None,
        multi_lora=False,
        lora_rank=0,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_type="canonical_lora",
        lora_A_init_method="kaiming",
        hf_lora_targets=["q_proj", "v_proj"],
        experts_shared_outer_loras=False,
        backend=Namespace(
            gradient_checkpointing=True,
            world_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            dp_replicate_size=1,
        ),
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    with pytest.raises(ValueError, match="Hopper"):
        build_model(args, device)
    full = build_miles_test_model(args, device)
    assert all(p.requires_grad and p.dtype == torch.bfloat16 for p in full.parameters())
    torch.testing.assert_close(full(ids), policy(ids).logits, rtol=0, atol=0)

    args.lora_rank = 4
    frozen = build_miles_test_model(args, device, reference=True)
    assert (
        full.backbone.is_gradient_checkpointing
        and not frozen.backbone.is_gradient_checkpointing
    )
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    torch.testing.assert_close(frozen(ids), ref(ids).logits, rtol=0, atol=0)
    with pytest.raises(ValueError, match="all Q/K/V/O"):
        build_miles_test_model(args, device)
    args.hf_lora_targets = [f"{proj}_proj" for proj in "qkvo"]
    attention = build_miles_test_model(args, device)
    assert {
        name.split(".")[-3]
        for name, p in attention.named_parameters()
        if p.requires_grad
    } == set(args.hf_lora_targets)
    adapter = LoRAConfig(rank=4, train_mlp=False, train_unembed=False)
    assert attention.lora_adapters == (adapter,)
    for model, lora in ((full, None), (attention, adapter)):
        count = model.flop_count(FlopBatch(lengths=(4, 7), lora=lora))
        assert policy_tflops(model, 2, seq_lens=[4, 7]) == count.total / 2e12
        assert (
            policy_tflops(model, 2, [4, 7], forward_only=True) == count.forward / 2e12
        )

    args.hf_lora_targets = [
        *(f"model.layers.*.self_attn.{proj}_proj" for proj in "qkvo"),
        "model.layers.*.mlp.experts.gate_up_proj",
        "model.layers.*.mlp.experts.down_proj",
        "lm_head",
    ]
    with pytest.raises(ValueError, match="experts-shared-outer-loras"):
        build_miles_test_model(args, device)
    args.experts_shared_outer_loras = True
    adapted = build_miles_test_model(args, device)
    logits = adapted(ids)
    torch.testing.assert_close(logits, full(ids), rtol=0, atol=0)
    logits.float().square().mean().backward()
    trainable = [p for p in adapted.parameters() if p.requires_grad]
    # Two factors per attention projection, six per expert bank, two for the head.
    assert len(trainable) == config.num_hidden_layers * (4 * 2 + 6) + 2
    assert all(p.dtype == torch.float32 and p.grad is not None for p in trainable)
