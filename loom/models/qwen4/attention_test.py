"""Compare packed Qwen4 updates to independent Transformers documents."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRotaryEmbedding,
    apply_rotary_pos_emb,
)

from loom import DType, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._sft import sft_step, train_step
from loom._testing import full_logits, run_cpu_workers
from loom.block_scaled_tensor import BlockScaledTensor
from loom.engine import PackedDocuments, _deterministic_training
from loom.kernels.attention.qsa.select import prepare_index
from loom.kernels.residual.hyper_connection import inject
from loom.layers.linear import Linear
from loom.training_state import TrainingState

from .._testing import process_group, zigzag_shard
from ..qwen3_5.attention import RMSNorm, rotary_tables
from .attention import Attention
from .checkpoint import PRESETS
from .model import Qwen4Moe
from .ple import PLE
from .residual import HyperConnection


@pytest.mark.gpu(sm_min=90)
def test_ngram_checkpoint_stays_on_host() -> None:
    from loom.block_scaled_tensor import broadcast_block_scaled
    from loom.fsdp import local_parameters
    from loom.kernels.host_embedding import host_embedding

    config = PRESETS["qwen4-35b-a3b"].config()
    config.num_hidden_layers = 2
    config.ngram_vocab_size_base = 32
    with torch.device("meta"):
        model = Qwen4Moe(config).bfloat16()
    (key,) = model.host_parameter_names
    shards = model.checkpoint_parts(torch.device("cuda"))[key]
    for i, part in enumerate(shards.values()):
        part.fill_(i)
    weight = model.get_parameter(key)
    assert weight.is_pinned() and not weight.requires_grad
    assert model.state_dict()[key].data_ptr() == weight.data_ptr()
    assert weight in local_parameters(model, Parallelism(num_gpus=2, fsdp=2))
    assert key in broadcast_block_scaled(model)
    rows = torch.arange(0, len(weight), len(weight) // len(shards), device="cuda")
    torch.testing.assert_close(
        host_embedding(weight, rows)[:, 0].float().cpu(),
        torch.arange(len(shards)).float(),
    )


def _norm(layer: RMSNorm, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
    out = F.rms_norm(x, (x.size(-1),), layer.weight + 1, layer.eps)
    return apply_rotary_pos_emb(out, cos=rotary[0], sin=rotary[1], unsqueeze_dim=2)


def _prepare(
    x: Tensor,
    gain: Tensor,
    eps: float,
    rotary: tuple[Tensor, Tensor],
    *,
    pool_keys: bool = False,
) -> Tensor:
    if pool_keys:
        x = x.unflatten(0, (-1, 4)).float().mean(1).to(x.dtype)
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    y = (y * (1 + gain.float())).to(x.dtype)
    cos, sin = (t.view(-1, t.size(-1))[: x.size(0)] for t in rotary)
    return apply_rotary_pos_emb(y, cos=cos, sin=sin)


@pytest.mark.gpu(sm_min=90)
def test_index_preparation() -> None:
    torch.manual_seed(55)
    x = torch.randn(8195, 5, 128, dtype=torch.bfloat16, device="cuda")
    gain = torch.randn(128, device=x.device)
    rotary = rotary_tables(torch.arange(x.size(0), device=x.device), 64, 1e7, x.dtype)
    for raw, pool in ((x[:, :4], False), (x[3:, 4:], True)):
        actual = prepare_index(raw, gain, 1e-6, rotary, pool_keys=pool)
        expected = _prepare(raw, gain, 1e-6, rotary, pool_keys=pool)
        assert torch.equal(actual, expected)


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    ("trainable", "combine"), [(False, True), (True, True), (True, False)]
)
@_deterministic_training()
def test_hyper_connection_replay(trainable: bool, combine: bool) -> None:
    torch.manual_seed(333)
    config = PRESETS["qwen4-35b-a3b"].config()
    layer = HyperConnection(config, combine).cuda().bfloat16().requires_grad_(False)
    layer.hc_norm.weight.normal_(std=0.3)
    ref = Qwen4ExpTextGatedResidual(config, combine).cuda().bfloat16()
    ref.load_state_dict(layer.state_dict())
    layer.requires_grad_(trainable)
    ref.requires_grad_(trainable)
    shape = (1, 1031 if trainable else 97, config.hidden_size * config.hc_count)
    hidden = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    update = torch.randn_like(hidden[..., : config.hidden_size], requires_grad=True)
    dm, dy = torch.randn_like(update), torch.randn_like(hidden)

    def run(fast: bool) -> tuple[Tensor, ...]:
        if fast:
            mixed, out, gates = layer(hidden)
        elif combine:
            mixed, out, gates = ref(hidden)
        else:
            mixed, out, gates = ref(hidden), hidden, None
        inputs = [hidden]
        if gates is not None and fast:
            out = inject(out, update, gates)
        elif gates is not None:
            out = out + (update.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)
        if gates is not None:
            inputs.append(update)
        weights = (layer if fast else ref).parameters() if trainable else ()
        grads = torch.autograd.grad((mixed, out), (*inputs, *weights), (dm, dy))
        return mixed, out, *grads

    actual = run(True)
    torch.testing.assert_close(actual, run(True), rtol=0, atol=0)
    # A short standalone read may select a different GEMM than a packed one.
    # Check the inference path against the corresponding training activations.
    with torch.no_grad():
        span = slice(5, 12)
        mixed, out, gates = layer(hidden[:, span])
        if gates is not None:
            out = inject(out, update[:, span], gates)
        assert torch.equal(mixed, actual[0][:, span])
        assert torch.equal(out, actual[1][:, span])
    exact = 3 + combine
    for i, (value, expected) in enumerate(zip(actual, run(False), strict=True)):
        # Weight gradients round BF16 intermediates differently.
        tolerance = 0.003 if i < exact else 0.006
        assert (
            value.float() - expected.float()
        ).norm() < tolerance * expected.float().norm()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("trainable", [False, True])
@_deterministic_training()
def test_hyper_connection_update_replay(trainable: bool) -> None:
    torch.manual_seed(334)
    config = PRESETS["qwen4-35b-a3b"].config()
    layer = HyperConnection(config).cuda().bfloat16().requires_grad_(trainable)
    hidden, update, gates = [
        torch.randn(1, 97, d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        for d in (
            config.hidden_size * config.hc_count,
            config.hidden_size,
            config.hc_count,
        )
    ]
    weights = tuple(layer.parameters()) if trainable else ()
    inputs = (hidden, update, gates, *weights)
    grads = tuple(torch.randn_like(x) for x in (update, hidden, gates))

    def run(replay: bool) -> tuple[Tensor, ...]:
        outputs = (
            layer(hidden, update, gates)
            if replay
            else layer(inject(hidden, update, gates))
        )
        return *outputs, *torch.autograd.grad(outputs, inputs, grads)

    torch.testing.assert_close(run(True), run(False), atol=0, rtol=0)


def _select(
    q: Tensor,
    keys: Tensor,
    flags: Tensor,
    lengths: tuple[tuple[int, int], ...],
    budget: int,
) -> None:
    query = key = 0
    for nq, nk in lengths:
        for i, row in enumerate(q[query : query + nq]):
            n = (i + nk - nq + 1) // 4
            if n > budget:
                groups = (
                    (row @ keys[key : key + n].T).relu().sum(0).topk(budget).indices
                )
                flags[query + i, 0] = (1 << groups).sum() | (1 << n)
        query += nq
        key += nk // 4


def _reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lengths: tuple[tuple[int, int], ...],
    flags: Tensor | None,
    *,
    budget: int,
) -> Tensor:
    # Each fixture document fits in one mask word.
    if flags is None:
        flags = torch.full((q.size(0), 1), -1, dtype=torch.int32)
    assert flags.size(1) == 1
    mask = torch.zeros(q.size(0), k.size(0), dtype=torch.bool)
    qs = ks = 0
    for nq, nk in lengths:
        bits = flags[qs : qs + nq] >> (torch.arange(nk) // 4)
        mask[qs : qs + nq, ks : ks + nk] = (bits & 1).tril(nk - nq).bool()
        qs += nq
        ks += nk
    return F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.transpose(0, 1),
        v.transpose(0, 1),
        attn_mask=mask,
        enable_gqa=True,
    ).transpose(0, 1)


def _packed(rank: int, init: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(333)
    with process_group(rank, init) as group:
        cfg = PRESETS["qwen4-35b-a3b"].config()
        cfg.vocab_size, cfg.eos_token_id = 256, 91
        cfg.ngram_vocab_size_base = 32
        cfg.ple_embed_dim = cfg.hidden_size = 32
        cfg.head_dim, cfg.hc_lowrank = 16, 8
        cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
        cfg.indexer_head_dim = cfg.indexer_budget = 8
        cfg._attn_implementation = "eager"

        attn, ref_attn = Attention(cfg), Qwen4ExpTextAttention(cfg, 3)
        hc, ref_hc = HyperConnection(cfg), Qwen4ExpTextGatedResidual(cfg)
        ple, ref_ple = PLE(cfg), Qwen4ExpTextPLELayer(cfg, 1, 0)
        rope = Qwen4ExpTextRotaryEmbedding(cfg)
        pairs = ((hc, ref_hc), (ple, ref_ple), (attn, ref_attn))
        for ours, ref in pairs:
            ref.load_state_dict(ours.state_dict())
        keys = [
            (i, k) for i, (m, _) in enumerate(pairs) for k, _ in m.named_parameters()
        ]
        weights, ref_weights = (
            [pairs[i][side].get_parameter(k) for i, k in keys] for side in (0, 1)
        )

        # Split in the middle of a group. EOS resets n-grams even inside a document.
        docs = (12, 4, 8, 32, 4)
        packed = PackedDocuments.from_lengths(docs, "cpu")
        # Give the longest document a 4x6 image span. QSA pools keys
        # across the image, including groups split between CP ranks.
        coords = packed.position_ids.expand(3, -1, -1).clone()
        start = sum(docs[:3]) + 2
        grid = torch.arange(24)
        coords[:, 0, start : start + 24] = 2 + torch.stack(
            (torch.zeros_like(grid), grid // 6, grid % 6)
        )
        coords[:, 0, start + 24 : start + 30] -= 18
        # The PLE history must use physical starts even when positions are offset.
        packed = PackedDocuments(docs, packed.position_ids + 7)
        cols, zigzag = zigzag_shard(packed, group)
        x = torch.randn(
            1, sum(docs), cfg.hc_count * cfg.hidden_size, requires_grad=True
        )
        ids = torch.randint(0, cfg.vocab_size, (1, sum(docs)))
        ids[:, 3] = 91
        dy = torch.randn_like(x)

        outputs = []
        for z, tokens, positions in zip(
            x.split(docs, 1), ids.split(docs, 1), coords.split(docs, -1), strict=True
        ):
            n = z.size(1)
            hidden = z + ref_ple(z, tokens, None)
            q, residual, gates = ref_hc(hidden)
            # Transformers switched from additive causal masks to cumulative counts.
            if hasattr(ref_attn.indexer, "block_topk"):
                mask = torch.full((1, 1, n, n), -torch.inf).triu_(1)
            else:
                mask = torch.arange(n + 1)[None]
            update = ref_attn(q, rope(q, positions), mask)[0]
            outputs.append(
                residual + (update.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)
            )
        expected = torch.cat(outputs, dim=1)
        expected_grad, *expected_weights = torch.autograd.grad(
            expected, (x, *ref_weights), dy, allow_unused=True
        )

        local = x[:, cols].detach().requires_grad_()
        layout = zigzag.contiguous()
        h = layout.to_contiguous(local)
        h = h + ple(h, layout.to_contiguous(ids[:, cols]), layout)
        q, h, gates = hc(h)
        with (
            patch.object(RMSNorm, "forward", _norm),
            patch("loom.models.qwen4.attention.prepare_index", _prepare),
            patch("loom.models.qwen4.attention.select_groups", _select),
            patch("loom.kernels.attention.qsa.attention.qwen_sparse_attn", _reference),
        ):
            rotary = rotary_tables(coords[:, :, cols], 4, 1e7, q.dtype)
            delta = attn(q, rotary, layout, coords)
        actual = layout.restore(inject(h, delta, gates))
        grad, *weight_grads = torch.autograd.grad(
            actual, (local, *weights), dy[:, cols], allow_unused=True
        )
        torch.testing.assert_close(actual, expected[:, cols])
        torch.testing.assert_close(grad, expected_grad[:, cols])
        # Full fine-tuning sums each rank's weight gradients. The indexer has none.
        for (_, key), got, want in zip(
            keys, weight_grads, expected_weights, strict=True
        ):
            assert (got is None) == (want is None) == ("indexer" in key), key
            if got is not None:
                dist.all_reduce(got, group=group)
                torch.testing.assert_close(got, want, msg=lambda m: f"{key}: {m}")


def test_packed_qwen4_update(tmp_path: Path) -> None:
    run_cpu_workers(_packed, (tmp_path / "store").as_uri())


def test_full_finetuning_freezes_the_indexer_and_host_table() -> None:
    from loom.models import build_model

    model = build_model(
        "qwen4-35b-a3b", device="meta", weights="pretrained", lora_rank=0
    )
    assert isinstance(model, Qwen4Moe)
    for key, param in model.named_parameters():
        frozen = ".indexer." in key or key in model.host_parameter_names
        assert param.requires_grad != frozen, key


def _full_finetuning(rank: int, store: str, ep: int, precision: DType) -> None:
    from .._testing_batch_invariance import _hybrid

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    with process_group(rank, f"file://{store}", "nccl", device_id=device):
        model = _hybrid("qwen4", device)
        assert isinstance(model, Qwen4Moe)
        excluded = model.full_finetuning_exclusions()
        for p in model.parameters():
            p.requires_grad_(p not in excluded)
        config = TrainingConfig(
            parallelism=Parallelism(num_gpus=2, cp=2, ep=ep, fsdp=2),
            training_precision=precision,
            microbatch_tokens=512,
            head_chunk_size=0,
        )
        # The middle document needs no recurrent boundary exchange on its
        # own. Its neighbors need padding and the last one uses the indexer.
        lengths = (7, 128, 273)
        ids = torch.randint(model.vocab_size, (1, sum(lengths)), device=device)
        batch = Microbatch(
            ids, packed=PackedDocuments.from_lengths(lengths, device), sr_seed=42
        )
        with Trainer(model, config) as trainer:
            assert (
                model.expert_precision(pretrained=False)["forward_arithmetic"]
                == precision
            )
            if precision == DType.MXFP8:
                assert any(
                    isinstance(m, Linear) and m.mxfp8_training for m in model.modules()
                )
            documents = [
                Microbatch(doc, sr_seed=i)
                for i, doc in enumerate(ids.split(lengths, 1))
            ]
            standalone = [full_logits(trainer, doc) for doc in documents]
            logits = torch.cat(standalone, dim=1)
            assert logits.isfinite().all() and logits.count_nonzero()
            torch.testing.assert_close(
                full_logits(trainer, batch), logits, rtol=0, atol=0
            )

            def step() -> dict[str, Tensor]:
                optimizer = trainer.optimizer
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state(device)
                result = train_step(
                    model,
                    optimizer,
                    [documents[1], batch],
                    context_group=trainer.context_group,
                )
                assert result.grad_norm > 0
                assert torch.equal(torch.get_rng_state(), cpu_rng)
                assert torch.equal(torch.cuda.get_rng_state(device), cuda_rng)
                snapshot = {}
                for name, param in model.named_parameters():
                    assert (param.grad is not None) == param.requires_grad, name
                    if param.grad is None:
                        continue
                    values = dict(
                        weight=param, grad=param.grad, **optimizer.state[param]
                    )
                    for key, value in values.items():
                        if isinstance(value, DTensor):
                            value = value.to_local()
                        parts = (
                            value.parts
                            if isinstance(value, BlockScaledTensor)
                            else (value,)
                        )
                        for i, part in enumerate(parts):
                            snapshot[f"{name}.{key}.{i}"] = (
                                part.detach().flatten().view(torch.uint8).clone()
                            )
                return snapshot

            # Replay an update with live FP32 masters and moments.
            sft_step(trainer, [batch])
            state = {"train": TrainingState(model, trainer.optimizer)}
            checkpoint = Path(store).parent / "checkpoint"
            dcp.save(state, checkpoint_id=checkpoint)
            expected = step()
            trainer.zero_grad()
            dcp.load(state, checkpoint_id=checkpoint)
            torch.testing.assert_close(step(), expected, rtol=0, atol=0)


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize("ep", [1, 2])
@pytest.mark.parametrize("precision", [DType.BF16, DType.MXFP8])
def test_full_finetuning_packing_and_replay(
    peer_store: str, ep: int, precision: DType
) -> None:
    torch.multiprocessing.spawn(
        _full_finetuning, args=(peer_store, ep, precision), nprocs=2
    )
