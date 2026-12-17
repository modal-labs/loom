from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from loom._testing import build_test_gpt_oss
from loom.engine import PackedDocuments, _deterministic_training, train_step
from loom.kernels.attention.fa4 import (
    _grouped_backward_config,
    _window_size,
    fa4_attention,
)
from loom.kernels.attention.relative.relative import relative_attention
from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.token_file import RaggedRows, file_microbatches
from loom.train import ActivationCheckpointing


def test_fa4_window_includes_current_token() -> None:
    assert _window_size(1) == (0, 0)
    assert _window_size(1024) == (1023, 0)
    assert _window_size(None) == (None, None)


@pytest.mark.parametrize(("group", "pack"), [(3, 1), (6, 2), (8, 8)])
def test_fa4_packed_backward_schedule(group: int, pack: int) -> None:
    # FA4 selects a backward config entirely from host metadata. Cross the
    # occupancy threshold on a simulated B300 without launching CUDA kernels.
    pytest.importorskip("flash_attn.cute.config")
    gpu = SimpleNamespace(major=10, minor=3, multi_processor_count=148)
    q = torch.empty(1, group * 4, 256, dtype=torch.bfloat16)
    k = torch.empty(1, 4, 256, dtype=torch.bfloat16)
    with patch("torch.cuda.get_device_properties", return_value=gpu):
        solo, mixed = (
            _grouped_backward_config(
                q, k, k, n, local=False, deterministic=True, batch_invariant=True
            )
            for n in (1, 64)
        )
        assert solo is not None and solo == mixed
        assert solo.pack_factor == pack and not solo.head_loop
        # Ordinary short packs still get FA4's occupancy-based heuristic.
        assert (
            _grouped_backward_config(
                q, k, k, 1, local=False, deterministic=True, batch_invariant=False
            )
            is None
        )


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize(
    ("path", "window"),
    [("dense", 1), ("dense", 1024), ("packed", 1024), ("relative", 1024)],
)
def test_fa4_sliding_window_boundary(path: str, window: int) -> None:
    pytest.importorskip("flash_attn.cute")
    lengths = (3, window + 1) if path != "dense" else (window + 1,)
    packed = PackedDocuments.from_lengths(lengths, "cuda") if path != "dense" else None
    q = torch.zeros(1, sum(lengths), 2, 128, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros(1, sum(lengths), 1, 128)
    v = torch.zeros_like(k)
    # Uniform scores. Mark the first excluded and oldest included keys in
    # separate channels so even a single extra key changes the output by ~1.
    v[:, -window - 1, :, 0] = window
    v[:, -window, :, 1] = window
    v.requires_grad_()

    def attend() -> torch.Tensor:
        if path == "relative":
            assert packed is not None
            rows = q.new_zeros(*q.shape[:-1], 16)
            bank = q.new_zeros(16, window)
            return relative_attention(
                q,
                k,
                v,
                rows,
                bank,
                packed.position_ids,
                window=window,
                documents=lengths,
            )[0]
        return fa4_attention(q, k, v, 128**-0.5, window, None, packed)

    expected = q.new_tensor([0, 1])
    with torch.inference_mode():
        torch.testing.assert_close(attend()[0, -1, 0, :2], expected)
    out = attend()
    torch.testing.assert_close(out[0, -1, 0, :2], expected)
    (dv,) = torch.autograd.grad(out[0, -1, 0, 0], v)
    weights = v.new_zeros(sum(lengths))
    weights[-window:] = 1 / window
    torch.testing.assert_close(dv[0, :, 0, 0], weights)


@pytest.mark.gpu(sm=(100, 103))
def test_fa4_wide_mqa_backward_is_repeatable() -> None:
    pytest.importorskip("flash_attn.cute")
    torch.manual_seed(73)
    # Enough KV work to trigger full packing, but a 128-head pack in FA4
    # can return different gradients on repeated calls.
    pairs = ((23, 23), (54, 83), (75, 132), (8, 13)) * 40
    nq, nk = map(sum, zip(*pairs, strict=True))
    q, k, v = (
        torch.randn(
            1, n, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for n, h in ((nq, 128), (nk, 1), (nk, 1))
    )
    sinks = torch.linspace(-2, 9, 128, device=q.device, dtype=q.dtype)
    dy = torch.randn_like(q)

    def backward() -> tuple[torch.Tensor, ...]:
        y = fa4_attention(q, k, v, 0.125, None, sinks, None, query_key_lengths=pairs)
        return torch.autograd.grad(y, (q, k, v), dy)

    with _deterministic_training():
        for first, second in zip(backward(), backward(), strict=True):
            assert torch.equal(first, second)


@pytest.mark.gpu(sm=(100, 103))
def test_gpt_oss_frozen_sink_packed_isolation() -> None:
    pytest.importorskip("flash_attn.cute")
    torch.manual_seed(81)
    # CP4 rank 1 sees two mirrored chunks per document. One document uses
    # two dense calls, while packing a neighbor uses one varlen call.
    pairs = ((1024, 2048), (1024, 7168), (512, 1024), (512, 3584))
    nq, nk = map(sum, zip(*pairs, strict=True))
    q, k, v = (
        torch.randn(
            1, n, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for n, h in ((nq, 64), (nk, 8), (nk, 8))
    )
    sinks = torch.linspace(-2, 9, 64, device=q.device, dtype=q.dtype)
    dy = torch.randn_like(q)
    with _deterministic_training():
        packed = fa4_attention(
            q, k, v, 0.125, None, sinks, None, query_key_lengths=pairs
        )
        grads = torch.autograd.grad(packed, (q, k, v), dy)
        qs = ks = 0
        for queries, keys in pairs[:2]:
            qr, kr = slice(qs, qs + queries), slice(ks, ks + keys)
            inputs = (q[:, qr], k[:, kr], v[:, kr])
            solo = fa4_attention(*inputs, 0.125, None, sinks, None)
            assert torch.equal(solo, packed[:, qr])
            expected = torch.autograd.grad(solo, inputs, dy[:, qr])
            for grad, ref, rows in zip(grads, expected, (qr, kr, kr), strict=True):
                assert torch.equal(grad[:, rows], ref)
            qs += queries
            ks += keys


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize("lengths", [(191,), (150, 41)])
def test_fa4_trainable_sink_gradients_match_flash_attn(
    lengths: tuple[int, ...],
) -> None:
    pytest.importorskip("flash_attn.cute")
    from flash_attn.cute import flash_attn_varlen_func

    torch.manual_seed(79)
    packed = PackedDocuments.from_lengths(lengths, "cuda")
    q, k, v = (
        torch.randn(
            1, sum(lengths), h, 64, device="cuda", dtype=torch.bfloat16
        ).requires_grad_()
        for h in (8, 2, 2)
    )
    sinks = torch.linspace(-2, 3, 8, device="cuda", dtype=q.dtype).requires_grad_()
    inputs, dy = (q, k, v, sinks), torch.randn_like(q)
    out = fa4_attention(q, k, v, 0.125, None, sinks, packed)
    expected, _ = flash_attn_varlen_func(
        q[0],
        k[0],
        v[0],
        cu_seqlens_q=packed.cu_seqlens,
        cu_seqlens_k=packed.cu_seqlens,
        softmax_scale=0.125,
        causal=True,
        learnable_sink=sinks,
    )
    for grad, ref in zip(
        torch.autograd.grad(out, inputs, dy),
        torch.autograd.grad(expected[None], inputs, dy),
        strict=True,
    ):
        assert (grad.float() - ref.float()).norm() / ref.float().norm() < 0.02


@pytest.mark.gpu(sm=(90, 100, 103))
def test_gpt_oss_fa4_forward_and_backward() -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("flash_attn.cute")
    torch.manual_seed(71)
    model = build_test_gpt_oss(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for layer in model.backbone.layers:
            assert layer.self_attn.sinks is not None
            layer.self_attn.sinks.copy_(torch.linspace(-2, 3, 4, device="cuda"))
    from loom._testing import random_hf_model

    reference = random_hf_model(model.backbone.config, "cuda", torch.bfloat16)
    reference.load_state_dict(model.state_dict())
    configure_gpt_oss_training(model, activation_checkpointing=None)
    ids = torch.randint(model.vocab_size, (1, 181), device="cuda")
    expected, output = reference(ids).logits, model(ids)
    adjoint = torch.randn_like(expected)
    expected.backward(adjoint)
    output.backward(adjoint)

    def relative_l2(value: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return (value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)

    assert relative_l2(output, expected) < 0.04
    for left, right in zip(model.backbone.layers, reference.model.layers, strict=True):
        for name in ("sinks", "q_proj.weight", "k_proj.weight", "v_proj.weight"):
            grad = left.self_attn.get_parameter(name).grad
            baseline = right.self_attn.get_parameter(name).grad
            assert grad is not None and baseline is not None
            assert relative_l2(grad, baseline) < 0.06


@pytest.mark.gpu(sm=(90, 100, 103))
def test_packed_fa4_separates_chats_and_matches_frozen_head_gradients() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("flash_attn.cute")
    torch.manual_seed(83)
    model = build_test_gpt_oss(
        device="cuda",
        dtype=torch.bfloat16,
        lora_adapters=[LoRAConfig(2, train_unembed=False)],
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B." in name or (".expert_lora." in name and name.endswith("_B")):
                p.normal_(std=0.01)
    configure_gpt_oss_training(
        model, activation_checkpointing=ActivationCheckpointing.LAYER
    )
    separate = deepcopy(model)
    lengths = [139, 25, 57]
    physical = [143, 25, 62]
    tokens = np.random.default_rng(7).integers(0, 512, sum(lengths), dtype=np.int32)
    rows = RaggedRows(tokens, np.cumsum([0, *lengths], dtype=np.int64))
    (pack,) = file_microbatches(
        rows, [tuple(lengths)], 0, 512, "cuda", packed_widths=[tuple(physical)]
    )
    baseline = file_microbatches(
        rows, [(n,) for n in lengths], 0, 512, "cuda", widths=physical
    )
    with torch.no_grad():
        logits = model(pack.input_ids, packed=pack.packed)
        expected = torch.cat([separate(b.input_ids) for b in baseline], dim=1)
        assert (
            logits.float() - expected.float()
        ).norm() / expected.float().norm() < 0.03
        altered = pack.input_ids.clone()
        altered[:, : physical[0]] = 41
        new = model(altered, packed=pack.packed)
        torch.testing.assert_close(
            logits[:, physical[0] :], new[:, physical[0] :], atol=0, rtol=0
        )
    grads = []
    losses = []
    for lm, batches in [(model, [pack]), (separate, baseline)]:
        trainable = [p for p in lm.parameters() if p.requires_grad]
        result = train_step(
            lm, torch.optim.SGD(trainable, lr=0.001), batches, head_chunk_size=64
        )
        assert result.target_tokens == sum(lengths) - len(lengths)
        losses.append(result.loss)
        step_grads = []
        for param in trainable:
            assert param.grad is not None
            step_grads.append(param.grad.flatten())
        grads.append(step_grads)
    assert losses[0] == pytest.approx(losses[1], rel=0.003)
    for packed_grad, ref in zip(*grads, strict=True):
        assert (packed_grad - ref).norm() / ref.norm().clamp_min(1e-8) < 0.08


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(("d", "dv"), [(64, 64), (128, 128), (192, 128), (256, 256)])
def test_fa4_packed_launch_bound_preserves_short_adjoint(d: int, dv: int) -> None:
    # Changing the launch bound can leave BF16 outputs identical but change
    # the saved LSE, which in turn changes dQ and dK.
    torch.manual_seed(8765)
    with torch.device("cuda"):
        heads = 8
        n = 113
        inputs = tuple(
            torch.randn(1, 1792, heads, dim, dtype=torch.bfloat16)
            for dim in (d, d, dv, dv)
        )

        def run(lengths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            size = sum(lengths)
            q, k, v, dy = (x[:, :size].detach().requires_grad_(True) for x in inputs)
            output = fa4_attention(
                q,
                k,
                v,
                d**-0.5,
                None,
                None,
                PackedDocuments.from_lengths(lengths, q.device),
                batch_invariant=True,
            )
            gradients = torch.autograd.grad(output, (q, k, v), dy)
            return tuple(x[:, :n] for x in (output, *gradients))

        expected = run((n,))
        for extra in (127, 273, 1024):
            torch.testing.assert_close(run((n, extra)), expected, rtol=0, atol=0)
