from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.configuration_utils import remap_legacy_layer_types
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

from loom.engine import PackedDocuments
from loom.train import ActivationCheckpointing, TrainingConfig

from .checkpoint import Nemotron3Config
from .mamba import Mamba2
from .model import Nemotron3

# The released layouts in miniature. As in every release, the mixer width and
# the grouped state fill 128-channel tiles, which the fused CUDA scan requires,
# and several Mamba heads share each group. Nano 4B is dense, with a head width
# that is not a power of two and a mixer width that is not a multiple of the
# hidden size. Super and Ultra route in a latent space and select more experts
# than the Triton top-k sorts.
SHAPES = {
    "dense": Nemotron3Config(
        layers_block_type=("mamba", "mlp", "attention", "mamba", "mlp"),
        hidden_size=48,
        intermediate_size=96,
        num_attention_heads=10,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=8,
        mamba_head_dim=80,
        ssm_state_size=64,
        n_groups=2,
        chunk_size=4,
        vocab_size=53,
    ),
    "moe": Nemotron3Config(
        layers_block_type=("mamba", "moe", "attention", "mamba", "moe"),
        hidden_size=64,
        intermediate_size=32,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=8,
        mamba_head_dim=16,
        ssm_state_size=64,
        n_groups=2,
        chunk_size=4,
        vocab_size=53,
        n_routed_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=64,
        routed_scaling_factor=2.5,
    ),
    "latent": Nemotron3Config(
        layers_block_type=("mamba", "moe", "attention", "mamba", "moe"),
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=12,
        mamba_head_dim=32,
        ssm_state_size=32,
        n_groups=4,
        chunk_size=4,
        vocab_size=53,
        n_routed_experts=32,
        num_experts_per_tok=18,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=96,
        moe_latent_size=32,
        routed_scaling_factor=5.0,
    ),
}


def randomize(model: nn.Module) -> None:
    """Move every gain, bias and decay off the value it is initialized to."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "conv1d" in name:
                # Keys and queries that follow the tokens, not a common bias:
                # otherwise the groups are nearly interchangeable.
                p.normal_(0, 0.5)
            elif p.ndim > 1:
                p.normal_(0, 0.13)
            elif name.endswith("dt_bias"):
                # In every layer, straddle softplus(x) = 1e-3, where transformers
                # clamps dt.
                heads = p.numel()
                p.copy_(torch.linspace(-10, 0, heads)[torch.randperm(heads)])
            elif name.endswith("A_log"):
                # Some heads decay slowly enough for the state carried between
                # the scan's chunks and between context shards to matter.
                p.uniform_(-2, 1)
            else:
                p.uniform_(0.5, 1.5)
        for name, bias in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Sigmoid scores lie in (0, 1), so this changes the selection.
                bias.normal_(0, 0.5)


def pin_routes(model: nn.Module, top_k: int) -> None:
    """Let a dominant bias select the same experts for every token.

    BF16 roundoff at a near tie in the top-k would otherwise reroute a token.
    """
    with torch.no_grad():
        for name, bias in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Spread over the bank, so that every expert shard keeps a route.
                bias[torch.arange(top_k) * bias.numel() // top_k] += 8


def fused_scan_only() -> AbstractContextManager[object]:
    """Fail a CUDA test that falls back from the scan kernels the releases run."""
    fallback = AssertionError("Mamba left the fused scan")
    return patch.object(Mamba2, "_reference", side_effect=fallback)


def build(c: Nemotron3Config, dtype: torch.dtype = torch.float32) -> Nemotron3:
    previous = torch.get_default_dtype()
    try:
        # As in the loader, a BF16 base keeps its Mamba decay and skip gain in FP32.
        torch.set_default_dtype(dtype)
        return Nemotron3(c)
    finally:
        torch.set_default_dtype(previous)


def reference(c: Nemotron3Config) -> NemotronHForCausalLM:
    cfg = asdict(c)
    cfg["layers_block_type"] = remap_legacy_layer_types(list(c.layers_block_type))
    hf = NemotronHForCausalLM(NemotronHConfig(**cfg, use_cache=False)).eval()
    hf.set_attn_implementation("eager")
    randomize(hf)
    for mixer in hf.modules():
        if isinstance(mixer, NemotronHMamba2Mixer):
            # Transformers ignores the configured limit and always clamps dt at
            # time_step_min. Scan with the limit this config asks of Loom.
            mixer.time_step_limit = c.time_step_limit
    return hf.requires_grad_(False)


def load_reference(model: Nemotron3, hf: NemotronHForCausalLM) -> None:
    model.load_state_dict(
        {k.replace("model.", "backbone.", 1): v for k, v in hf.state_dict().items()}
    )


def _logits_and_input_gradients(
    model: Nemotron3, hf: NemotronHForCausalLM, lengths: tuple[int, ...]
) -> dict[str, tuple[Tensor, Tensor]]:
    # Test the backward pass used with a frozen LoRA base by differentiating
    # through every mixer to the input embeddings.
    model.requires_grad_(False)
    actual_embed = model.backbone.embeddings.weight.requires_grad_()
    expected_embed = hf.model.embeddings.weight.requires_grad_()
    ids = torch.randint(model.vocab_size, (1, sum(lengths)))
    expected = torch.cat([hf(doc).logits for doc in ids.split(lengths, dim=1)], dim=1)
    device = actual_embed.device
    actual = model(ids.to(device), packed=PackedDocuments.from_lengths(lengths, device))
    # Rounded to BF16, so that both backward passes start from the same values.
    cotangent = torch.randn_like(expected).bfloat16().float()
    expected.backward(cotangent)
    actual.backward(cotangent.to(actual))
    assert actual_embed.grad is not None and expected_embed.grad is not None
    return {
        "logits": (actual.detach().float().cpu(), expected.detach()),
        "embedding gradient": (actual_embed.grad.float().cpu(), expected_embed.grad),
    }


@pytest.mark.parametrize("floor", [0.0, 1e-3])
@pytest.mark.parametrize("shape", SHAPES)
def test_packed_logits_and_input_gradients_match_transformers(
    shape: str, floor: float
) -> None:
    torch.manual_seed(104)
    c = replace(SHAPES[shape], time_step_limit=(floor, float("inf")))
    hf = reference(c)
    model = build(c).eval()
    load_reference(model, hf)
    pairs = _logits_and_input_gradients(model, hf, (5, 9, 3))
    # FP32 roundoff uses at most 0.4 of either bound. The dt floor alone moves
    # the logits by 0.01.
    torch.testing.assert_close(*pairs["logits"], atol=6e-6, rtol=3e-5)
    torch.testing.assert_close(*pairs["embedding gradient"], atol=3e-4, rtol=1e-4)


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    ("checkpointing", "gradient_bound"),
    [
        (None, 0.035),
        (ActivationCheckpointing.LAYER, 0.035),
        # Backward rebuilds relu² from three mantissa bits of each preactivation.
        (ActivationCheckpointing.PREACT_MXFP8, 0.05),
    ],
)
@pytest.mark.parametrize("shape", SHAPES)
def test_cuda_bf16_kernels_match_fp32_transformers(
    shape: str, checkpointing: ActivationCheckpointing | None, gradient_bound: float
) -> None:
    torch.manual_seed(104)
    c = SHAPES[shape]
    hf = reference(c)
    pin_routes(hf, c.num_experts_per_tok)
    model = build(c, torch.bfloat16).cuda()
    # Keep the weights on the BF16 grid so that only the arithmetic differs.
    load_reference(model, hf.bfloat16().float())
    model.configure_training(TrainingConfig(activation_checkpointing=checkpointing))
    # Cross the scan's 64-token chunks and leave a ragged last document.
    with fused_scan_only():
        pairs = _logits_and_input_gradients(model, hf, (37, 150, 70))
    for name, (actual, expected) in pairs.items():
        error = (actual - expected).norm() / expected.norm()
        print(f"{shape} {checkpointing} {name}: BF16 relative L2 {error:.4g}")
        # The bounds are 1.5 times the largest error on a B300. Plain BF16
        # autograd is as far from the oracle. A wrong group, skip gain or route
        # is over five times farther.
        assert error < (0.016 if name == "logits" else gradient_bound), name
