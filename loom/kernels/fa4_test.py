from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom.engine import _deterministic_training, train_step
from loom.kernels.fa4 import fa4_attention
from loom.models import build_model
from loom.models.gpt_oss import configure_gpt_oss_training
from loom.token_file import RaggedRows, file_microbatches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 uses CUDA")
def test_fa4_wide_mqa_backward_is_repeatable() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell FA4 backward packing regression")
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 uses CUDA")
def test_gpt_oss_fa4_forward_and_backward() -> None:
    if torch.cuda.get_device_capability()[0] not in (9, 10, 11):
        pytest.skip("FA4 training with sinks needs Hopper or datacenter Blackwell")
    pytest.importorskip("transformers")
    pytest.importorskip("flash_attn.cute")
    torch.manual_seed(71)
    model = build_model("gpt-oss-tiny", device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for layer in model.backbone.layers:
            layer.self_attn.sinks.copy_(torch.linspace(-2, 3, 4, device="cuda"))
    reference = deepcopy(model)
    configure_gpt_oss_training(model, attention="fa4", checkpoint_layers=False)
    assert model.backbone.config._attn_implementation == "loom_fa4"
    ids = torch.randint(model.vocab_size, (1, 181), device="cuda")
    expected, output = reference(ids), model(ids)
    adjoint = torch.randn_like(expected)
    expected.backward(adjoint)
    output.backward(adjoint)

    def relative_l2(value: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return (value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)

    assert relative_l2(output, expected) < 0.04
    for left, right in zip(
        model.backbone.layers, reference.backbone.layers, strict=True
    ):
        for name in ("sinks", "q_proj.weight", "k_proj.weight", "v_proj.weight"):
            grad = left.self_attn.get_parameter(name).grad
            baseline = right.self_attn.get_parameter(name).grad
            assert relative_l2(grad, baseline) < 0.06


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 uses CUDA")
@pytest.mark.parametrize("checkpoint", [False, True])
def test_packed_fa4_separates_chats_and_matches_fused_head_gradients(
    checkpoint: bool,
) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("flash_attn.cute")
    if torch.cuda.get_device_capability()[0] not in (9, 10, 11):
        pytest.skip("FA4 sink backward requires Hopper or datacenter Blackwell")
    torch.manual_seed(83)
    model = build_model(
        "gpt-oss-tiny", device="cuda", dtype=torch.bfloat16, lora_rank=2
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B." in name or (".expert_lora." in name and name.endswith("_B")):
                p.normal_(std=0.01)
    configure_gpt_oss_training(model, attention="fa4", checkpoint_layers=checkpoint)
    model.lm_head.loom_head_backend = "fused"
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
        grads.append([param.grad.flatten() for param in trainable])
    assert losses[0] == pytest.approx(losses[1], rel=0.003)
    for packed_grad, ref in zip(*grads, strict=True):
        assert (packed_grad - ref).norm() / ref.norm().clamp_min(1e-8) < 0.08
