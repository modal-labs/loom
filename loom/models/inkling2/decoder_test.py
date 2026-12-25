from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch
from loom.kernels.attention.relative.attention_test import reference_attention
from loom.kernels.attention.relative.normalize import NormalizeProjections
from loom.kernels.rounding import RoundingKey, RoundingStream
from loom.layers.context import TokenLayout
from loom.multimodal import ImageBatch, ImageFeatures
from loom.train import ActivationCheckpointing, TrainingConfig

from .._testing import process_group
from .checkpoint import Inkling2Config, LoopConfig
from .decoder import _Controller, _Norm
from .model import Inkling2
from .moe import MoE


@contextmanager
def _decoder_attention() -> Generator[None]:
    # These tiny CPU fixtures exercise decoder routing and context exchange.
    # Leave the projections unchanged in place of the CUDA normalization.
    with (
        reference_attention(),
        patch.object(
            NormalizeProjections, "apply", lambda q, k, v, r, *_: (q, k, v, r)
        ),
    ):
        yield


@_decoder_attention()
def _check_packed_decoder(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(12)
    with process_group(rank, rendezvous) as group:
        config = replace(
            _small_config(), loop_config=None, sliding_window_size=4, rel_extent=4
        )
        model = Inkling2(config)
        # Both images and convolution histories cross rank boundaries.
        ids = torch.arange(20)[None]
        packed = PackedDocuments((4, 16), ids + 7)
        image = ImageFeatures(
            torch.randn(3, 32), torch.tensor([5, 7, 13]), torch.arange(16).expand(3, -1)
        )
        batch = Microbatch(ids, packed=packed, images=(None, image))
        layout = TokenLayout(documents=packed)
        local = prepare_microbatch(batch, group)
        columns = local["images"].columns
        projection = model.decoder_layers()[0].attn.wq_du.weight.requires_grad_()
        with patch.object(MoE, "forward", lambda self, x, pass_index=0: x):
            expected = model.forward_hidden(ids, layout=layout, images=batch._images)
            # Offset positions cannot grant access to the preceding document.
            changed = ids.clone()
            changed[:, :4] += 1
            other = model.forward_hidden(changed, layout=layout, images=batch._images)
            torch.testing.assert_close(expected[:, 4:], other[:, 4:], atol=0, rtol=0)
            actual = model.forward_hidden(
                local["input_ids"], layout=local["layout"], images=local["images"]
            )
            torch.testing.assert_close(actual, expected[:, columns])
            dy = torch.randn_like(expected)
            (reference,) = torch.autograd.grad(expected, projection, dy)
            (grad,) = torch.autograd.grad(actual, projection, dy[:, columns])
            dist.all_reduce(grad)
            torch.testing.assert_close(grad, reference)


def test_segmented_cp_preserves_packed_attention_convolution_and_images(
    tmp_path: Path,
) -> None:
    run_cpu_workers(_check_packed_decoder, (tmp_path / "gloo").as_uri())


@pytest.mark.gpu(sm_min=90)
def test_recurrent_gates_and_input_gradients() -> None:
    """Check both frozen gate projections and the FP32 residual against eager."""
    torch.manual_seed(19)
    width = 2304
    gate = _Controller(width, 64, 1e-6).to("cuda", torch.bfloat16).requires_grad_(False)
    norm = _Norm(width, gate.eps).to("cuda", torch.bfloat16).requires_grad_(False)
    norm.weight.normal_()
    x, message = torch.randn(
        2, 1, 257, width, device="cuda", requires_grad=True
    ).unbind()
    saved = []

    def record(t: torch.Tensor) -> torch.Tensor:
        saved.append((t.shape, t.dtype))
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = gate(x, message, norm)
    assert ((257, 64), torch.bfloat16) in saved
    assert ((257, 2 * width), torch.float32) not in saved
    pair = F.rms_norm(torch.stack((x, message), dim=-2), (width,), eps=gate.eps)
    latent = F.linear(pair.flatten(-2).bfloat16(), gate.down_weight).float()
    gain = F.linear(latent, gate.gain_weight.float()).tanh()
    forget = F.linear(latent, gate.forget_weight.float()).tanh()
    expected = F.rms_norm(
        x * (1 - forget) + message * gain, (width,), norm.weight.float(), norm.eps
    ).bfloat16()
    dy = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, (x, message), dy)
    replay = checkpoint(gate, x, message, norm, use_reentrant=False)
    torch.testing.assert_close(
        torch.autograd.grad(replay, (x, message), dy), actual_grads, atol=0, rtol=0
    )
    reference_grads = torch.autograd.grad(expected, (x, message), dy)
    for actual, ref in zip(
        (out, *actual_grads), (expected, *reference_grads), strict=True
    ):
        assert (actual.float() - ref.float()).norm() < 0.002 * ref.float().norm()


def _small_config() -> Inkling2Config:
    return Inkling2Config(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
        n_layers_per_attn_res_block=2,
        loop_config=LoopConfig(core_start=2, core_end=6, num_passes=3, gate_rank=4),
    )


def test_configure_training_prepares_decoded_experts() -> None:
    config = _small_config()
    model = Inkling2(config)
    model.configure_training(TrainingConfig())
    x = torch.randn(1, 2, config.hidden_size)
    assert model.decoder_layers()[0].mlp(x).shape == x.shape


@_decoder_attention()
@patch("loom.models.moe.training_gpu_family", lambda device: "blackwell")
@patch(
    "loom.kernels.moe.weights.blockscaled.training_gpu_family",
    lambda device: "blackwell",
)
@patch(
    "loom.kernels.moe.weights.blockscaled._weight_operand",
    lambda bank, *, padding: Mock(qdata=bank.values),
)
@patch("loom.models.moe.run_moe", side_effect=lambda plan, x, *args, **kwargs: x)
def test_loop_rounding_matches_unrolled_layers(run: Mock) -> None:
    def streams(config: Inkling2Config) -> list[int]:
        model = Inkling2(config)
        model.configure_training(TrainingConfig(expert_grad_rounding="stochastic"))
        ids = torch.arange(7)[None]
        run.reset_mock()
        model.backbone(ids, TokenLayout.from_rows(ids))
        return [
            bank.activation_rounding(1).stream_id
            for call in run.call_args_list
            for bank in call.args[-2:]
        ]

    config = _small_config()
    actual = streams(config)
    layers = 2 + 3 * 4 + 2  # Prefix, three passes over the core, suffix.
    key = RoundingKey(0)
    assert actual == [
        key.site(f"experts.{i}").site(name).draws(1, RoundingStream.EXPERT_DY).stream_id
        for i in range(layers)
        for name in ("gate_up_proj", "down_proj")
    ]
    unrolled = replace(config, loop_config=None, num_hidden_layers=layers)
    assert actual == streams(unrolled)


def test_loop_restarts_from_prefix_and_preserves_message_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(71)
    config = _small_config()
    model = Inkling2(config)
    decoder = model.backbone
    # Keep the MLP message active without requiring packed expert weights.
    monkeypatch.setattr(MoE, "forward", lambda self, x, pass_index=0: x)
    ids = torch.randint(config.vocab_size, (1, 7))
    packed = PackedDocuments.from_lengths((3, 4), "cpu")
    layout = TokenLayout(documents=packed)
    queries = (
        decoder.middle_cycle_cross_pass_queries.requires_grad_(),
        decoder.middle_cycle_cross_pass_kv_queries.requires_grad_(),
    )
    with _decoder_attention():
        expected = decoder(ids, layout)
        # Features replace normalized text rows unchanged, including their scale.
        features = torch.full((2, config.hidden_size), 0.25)
        indices = torch.tensor([1, 4])
        images = ImageBatch(features, indices, packed.position_ids.expand(3, -1, -1))
        first_layer = Mock(return_value=None)
        with decoder.layers[0].register_forward_pre_hook(first_layer):
            decoder(ids, layout, images=images)
        inputs = decoder.embed_norm(decoder.embed(ids))
        inputs[0, indices] = features
        torch.testing.assert_close(first_layer.call_args.args[1][0], inputs)

        dy = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, queries, dy)
        assert all((g.norm(dim=-1) > 0).all() for g in gradients)
        projection = model.decoder_layers()[3].attn.wq_du
        for policy in ActivationCheckpointing:
            model.configure_training(TrainingConfig(activation_checkpointing=policy))
            calls = Mock(return_value=None)
            with projection.register_forward_pre_hook(calls):
                actual = decoder(ids, layout)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, queries, dy), gradients
                )
            # One projection per pass. Only whole-layer checkpointing replays it.
            if policy.whole_layer:
                assert calls.call_count > 3
            else:
                assert calls.call_count == 3

        # With gates off, repeating the core must give the single-pass answer.
        with torch.no_grad():
            for name, param in decoder.named_parameters():
                if name.endswith("down_weight"):
                    param.zero_()
            repeated = decoder(ids, layout)
            decoder.config = replace(config, loop_config=None)
            torch.testing.assert_close(repeated, decoder(ids, layout))
