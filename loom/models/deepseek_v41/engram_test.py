from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models
from torch.nn import functional as F

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments
from loom.layers.context import contiguous_context
from loom.parallelism import ContextShard, ContiguousShard

from .checkpoint import DeepseekV41Config
from .engram import Engram


def _config() -> DeepseekV41Config:
    return DeepseekV41Config(
        hidden_size=128,
        vocab_size=9,
        engram_compressed_vocab_size=6,
        engram_num_embeddings=(90, 228),
        engram_n_heads=2,
        engram_vocab_size=7,
        engram_head_dim=32,
    )


def _tokenizer(directory: Path) -> None:
    tokens = ["A", "a", "PAD", "b", "B", "c", "É", "e", " "]
    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}))
    tokenizer.save(str(directory / "tokenizer.json"))


def _check_rows(rank: int, directory: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        layer = Engram(_config(), 14)
        layer._prepare_hash(directory, torch.device("cpu"))
        # DeepSeek reference rows for "A b É <space> c B a". The second
        # document starts fresh and uses the normalized form of "É".
        expected = torch.tensor(
            [
                [21, 40, 91, 124, 175, 186],
                [26, 36, 86, 119, 172, 218],
                [4, 52, 61, 130, 168, 218],
                [26, 48, 76, 115, 174, 207],
                [19, 54, 79, 116, 172, 200],
                [7, 41, 76, 134, 155, 194],
                [13, 51, 73, 113, 139, 190],
            ]
        )
        expected = torch.cat((expected, expected[:4]), 0)
        ids = torch.tensor([[0, 3, 6, 8, 5, 4, 1, 0, 3, 7, 8]])
        packed = PackedDocuments.from_lengths((7, 4), "cpu")
        widths = (5, 6)
        start = sum(widths[:rank])
        cols = slice(start, start + widths[rank])
        pos = packed.position_ids[:, cols]
        group = dist.group.WORLD
        assert group is not None
        cp = ContiguousShard(group, pos, packed, start, ids.size(1), widths)
        rows = layer.hash_ids(ids[:, cols], pos, cp)
        torch.testing.assert_close(rows[0], expected[cols])
        # An image ending exactly at a rank boundary resets the next rank's
        # n-gram history just as a fresh document would.
        mask = torch.arange(ids.size(1))[None] == widths[0] - 1
        rows = layer.hash_ids(ids[:, cols], pos, cp, mask[:, cols])
        if rank == 1:
            tail = layer.hash_ids(ids[:, 5:7], torch.arange(2)[None])
            torch.testing.assert_close(rows[:, :2], tail)
            torch.testing.assert_close(rows[0, 2:], expected[7:])

        # Every document now straddles the same pair of CP ranks. A short
        # shard can contain fewer tokens than the rolling n-gram history.
        packed = PackedDocuments.from_lengths((8, 4), "cpu")
        ids = torch.cat((ids[:, :7], ids[:, :1], ids[:, 7:]), dim=1)
        cols = torch.tensor(
            [2 * rank, 2 * rank + 1, 6 - 2 * rank, 7 - 2 * rank, 8 + rank, 11 - rank]
        )
        mask = torch.arange(ids.size(1))[None] == 9
        expected = layer.hash_ids(ids, packed.position_ids, image_mask=mask)
        zigzag = ContextShard(group, packed.position_ids[:, cols], packed, 2 * rank, 12)
        with contiguous_context(zigzag, per_document=True) as layout:
            shard = layout.shard
            assert shard is not None
            rows = layer.hash_ids(
                layout.to_contiguous(ids[:, cols]),
                shard.position_ids,
                shard,
                layout.to_contiguous(mask[:, cols]),
            )
            torch.testing.assert_close(layout.restore(rows), expected[:, cols])
    finally:
        dist.destroy_process_group()


def test_packed_engram_hash(tmp_path: Path) -> None:
    _tokenizer(tmp_path)
    run_cpu_workers(_check_rows, tmp_path)


@pytest.mark.gpu(sm_min=90)
def test_host_engram_gradients(tmp_path: Path) -> None:
    _tokenizer(tmp_path)
    torch.manual_seed(23)
    c = _config()
    with torch.device("cuda"):
        layer = Engram(c, 14).requires_grad_(False)
    layer.wkv.bfloat16()
    layer.prepare_host(tmp_path, torch.device("cuda"))
    layer.embed.weight.copy_(torch.randn_like(layer.embed.weight, dtype=torch.float32))
    layer.embed.scale.copy_(
        torch.rand_like(layer.embed.scale, dtype=torch.float32) + 0.1
    )
    layer.q_weight.normal_()
    layer.k_weight.normal_()
    ids = torch.randint(0, c.vocab_size, (1, 37), device="cuda")
    pos = torch.arange(37, device="cuda")[None]
    x = torch.randn(
        1,
        37,
        c.hc_mult,
        c.hidden_size,
        dtype=torch.bfloat16,
        device="cuda",
        requires_grad=True,
    )
    dy = torch.randn_like(x)
    actual = layer(x, ids, pos)
    table = layer.embed.weight.float() * layer.embed.scale.float().repeat_interleave(
        32, -1
    )
    rows = table.cuda().bfloat16()[layer.hash_ids(ids, pos)]
    kv = layer.wkv(rows.flatten(-2)).float().unflatten(-1, (c.hc_mult + 1, -1))
    keys, value = kv.split((c.hc_mult, 1), -2)
    h = x.float()
    q = F.rms_norm(h, (c.hidden_size,), eps=c.rms_norm_eps) * layer.q_weight
    k = F.rms_norm(keys, (c.hidden_size,), eps=c.rms_norm_eps) * layer.k_weight
    dots = (q * k).sum(-1, keepdim=True) / c.hidden_size**0.5
    gate = (dots.sign() * dots.abs().clamp_min(1e-6).sqrt()).sigmoid()
    expected = (h + gate * value).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.001)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, dy)[0],
        torch.autograd.grad(expected, x, dy)[0],
        rtol=0.01,
        atol=0.001,
    )
