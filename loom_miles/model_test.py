from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from loom._testing import build_miles_test_model, random_hf_model, small_gpt_oss_config
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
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
    assert full.checkpointing is not None and frozen.checkpointing is None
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


def test_miles_qwen3_dense_targets(tmp_path: Path) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from loom.models.qwen3 import Qwen3
    from loom.models.qwen3.model_test import _write_fp8_checkpoint
    from loom_miles.model import _load_policy

    config = Qwen3Config(
        hidden_size=32,
        num_attention_heads=2,
        head_dim=16,
        num_key_value_heads=1,
        intermediate_size=64,
        num_hidden_layers=1,
        vocab_size=71,
        tie_word_embeddings=True,
        use_cache=False,
    )
    source = Qwen3ForCausalLM(config).bfloat16()
    source.set_attn_implementation("eager")
    source.save_pretrained(tmp_path)
    targets = [
        *(f"model.layers.*.self_attn.{name}_proj" for name in "qkvo"),
        *(f"model.layers.*.mlp.{name}_proj" for name in ("gate", "up", "down")),
    ]
    args = Namespace(
        hf_checkpoint=tmp_path,
        ref_load=tmp_path,
        multi_lora=False,
        lora_adapter_path=None,
        lora_rank=4,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_type="canonical_lora",
        lora_A_init_method="kaiming",
        hf_lora_targets=targets,
        experts_shared_outer_loras=False,
        backend=Namespace(
            world_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            dp_replicate_size=1,
        ),
    )
    device = torch.device("cpu")
    model = _load_policy(args, device, reference=False)
    assert isinstance(model, Qwen3)
    assert set(model.lora_targets) == {t.replace("*", "0") for t in targets}
    assert model.lm_head.weight is model.backbone.embed_tokens.weight
    ids = torch.tensor([[1, 2, 3, 4]])
    reference = _load_policy(args, device, reference=True)
    assert isinstance(reference, Qwen3)
    torch.testing.assert_close(model(ids), reference(ids), rtol=0, atol=0)
    args.hf_lora_targets = targets[:-1]
    with pytest.raises(ValueError, match="gate, up and down"):
        _load_policy(args, device, reference=False)

    args.hf_checkpoint = tmp_path / "fp8"
    _write_fp8_checkpoint(args.hf_checkpoint)
    args.hf_lora_targets = targets
    packed = _load_policy(args, device, reference=False)
    assert isinstance(packed, Qwen3)
    assert packed.fp8 and packed.lora_targets == model.lora_targets
    args.lora_rank = 0
    with pytest.raises(ValueError, match="--lora-rank"):
        _load_policy(args, device, reference=False)


def test_miles_inkling2_checkpoint_and_rollout_paths(tmp_path: Path) -> None:
    from transformers import AutoConfig

    from loom.models.inkling2 import Inkling2
    from loom.parallelism import Parallelism
    from loom_miles.inkling2 import resolve_targets
    from loom_miles.model import _load, _lora

    targets = resolve_targets(["attn", "unembed"], None)
    args = Namespace(
        lora_alpha=32,
        lora_rank=32,
        lora_type="canonical_lora",
        lora_dropout=0.0,
        hf_lora_targets=targets,
    )
    for kind, depth, context, pad in (
        ("inkling2_loop", 24, 1048576, 199999),
        ("inkling2_loop", 24, 524288, 199998),
        ("inkling2", 48, 1048576, 199999),
    ):
        config = {
            "model_type": kind,
            "text_config": {"num_hidden_layers": depth, "model_max_length": context},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        model = _load(tmp_path, torch.device("meta"), layout=Parallelism())
        assert (
            AutoConfig.from_pretrained(tmp_path).get_text_config().num_hidden_layers
            == depth
        )
        assert isinstance(model, Inkling2)
        assert model.max_seq_len == context
        assert model.pad_token_id == pad
        model.attach_adapters((_lora(args, model),))
        assert len(model.lora_targets) == 6 * depth + 1
        assert set(model.lora_targets) == {
            path.replace("*", str(i)) for path in targets for i in range(depth)
        }
    with pytest.raises(ValueError, match="Inkling 2 LoRA"):
        resolve_targets(["attn", "mlp"], None)
