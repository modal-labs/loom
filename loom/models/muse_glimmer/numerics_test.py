from __future__ import annotations

import torch
from torch.nn import functional as F

from loom import LoRAConfig, TrainingConfig
from loom._testing import (
    small_muse_glimmer_config,
    small_muse_glimmer_multimodal_config,
)
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.train import ActivationCheckpointing

from .model import MuseGlimmer


def test_bf16_decoder_matches_transformers() -> None:
    from transformers import AutoModel

    torch.manual_seed(521)
    config = small_muse_glimmer_config()
    # Construct in BF16 so the nonpersistent rotary frequencies stay in FP32.
    reference = AutoModel.from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    native = MuseGlimmer(config, device="cpu", dtype=torch.bfloat16)
    native.backbone.load_state_dict(reference.state_dict())
    ids = torch.randint(1, config.vocab_size, (2, 17))
    actual = native.forward_hidden(ids)
    expected = reference(ids).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(expected)
    actual.backward(dy)
    expected.backward(dy)
    for name, p in native.backbone.named_parameters():
        torch.testing.assert_close(
            p.grad, reference.get_parameter(name).grad, rtol=0, atol=0, msg=name
        )


def test_logits_and_chunked_sft_gradients_match_transformers() -> None:
    from transformers import MuseGlimmerForConditionalGeneration

    torch.manual_seed(305)
    config = small_muse_glimmer_config()
    # Put logits in the nonlinear region of the softcap even at tiny width.
    config.final_logit_softcapping = 0.05
    reference = MuseGlimmerForConditionalGeneration(
        small_muse_glimmer_multimodal_config(config)
    )
    reference.set_attn_implementation("eager")
    for name, p in reference.named_parameters():
        if "layernorm.weight" in name:
            torch.nn.init.normal_(p, std=0.1)
    native = MuseGlimmer(config, device="cpu", dtype=torch.float32)
    native.backbone.load_state_dict(reference.model.language_model.state_dict())
    native.lm_head.load_state_dict(reference.lm_head.state_dict())

    ids = torch.randint(1, config.vocab_size, (2, 11))
    placeholders = torch.tensor([[1, 200091, 200092, 2]])
    torch.testing.assert_close(native(placeholders), reference(placeholders).logits)
    logits = reference(ids).logits
    torch.testing.assert_close(native(ids), logits)
    scores = -F.cross_entropy(
        logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none"
    )
    torch.testing.assert_close(native(ids, head_chunk_size=7), scores)
    loss = native(ids, head_chunk_size=7, loss_scale=1 / scores.numel())
    torch.testing.assert_close(loss, -scores.mean())
    loss.backward()
    (-scores.mean()).backward()
    for name, p in native.named_parameters():
        assert p.grad is not None
        torch.testing.assert_close(p.grad, reference.get_parameter(name).grad, msg=name)


@reference_attention()
def test_checkpointed_packed_attention_and_mlp_adapters() -> None:
    torch.manual_seed(13)
    model = MuseGlimmer(small_muse_glimmer_config(), device="cpu", dtype=torch.float32)
    model.attach_adapters(
        (LoRAConfig(4, train_mlp=False), LoRAConfig(2, train_attn=False))
    )
    # Attention and SwiGLU both name their gate "gate_proj".
    for layer in model.decoder_layers():
        assert layer.self_attn.gate_proj.lora_target == "train_attn"
        assert layer.mlp.gate_proj.lora_target == "train_mlp"
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)

    lengths = (5, 7)
    ids = torch.randint(1, model.vocab_size, (1, sum(lengths)))
    slots = torch.arange(2).repeat_interleave(torch.tensor(lengths))[None]
    expected = torch.cat(
        [
            model(doc, adapter_slots=torch.full_like(doc, i))
            for i, doc in enumerate(ids.split(lengths, dim=1))
        ],
        dim=1,
    )
    dy = torch.randn_like(expected)
    expected.backward(dy)
    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    model.configure_training(
        TrainingConfig(activation_checkpointing=ActivationCheckpointing.LAYER)
    )
    actual = model(
        ids, adapter_slots=slots, packed=PackedDocuments.from_lengths(lengths, "cpu")
    )
    torch.testing.assert_close(actual, expected)
    actual.backward(dy)
    for name, grad in grads.items():
        assert grad is not None
        torch.testing.assert_close(model.get_parameter(name).grad, grad, msg=name)
