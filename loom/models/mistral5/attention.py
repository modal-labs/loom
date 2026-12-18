"""NemoChonk NoPE multi-query attention with a frozen, per-layer DSA indexer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.flops import FlopBatch, FlopCount
from loom.kernels.attention.cp_gather import gather_kv, query_regions
from loom.kernels.attention.sparse_mla.mla_indexer import select_indices
from loom.kernels.attention.sparse_mla.sparse_mqa import sparse_mqa
from loom.layers.linear import Linear, linear_flops, project_attention_qkv
from loom.parallelism import ContextLayout, context_documents

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard

    from .checkpoint import Mistral5Config


type Lengths = tuple[tuple[int, int], ...]


class Indexer(nn.Module):
    def __init__(self, c: Mistral5Config) -> None:
        super().__init__()
        h, n, d = c.hidden_size, c.index_n_heads, c.index_head_dim
        self.heads, self.width, self.topk = n, d, c.index_topk
        self.q_input_norm = nn.LayerNorm(h, eps=c.index_norm_eps)
        self.wq_b = Linear(h, n * d, bias=False)
        self.wk = Linear(h, d, bias=False)
        self.k_norm = nn.LayerNorm(d, eps=c.index_norm_eps)
        self.weights_proj = Linear(h, n, bias=False)

    @torch.no_grad()
    def keys(self, x: Tensor) -> Tensor:
        return self.k_norm(self.wk(x))

    @torch.no_grad()
    def forward(self, x: Tensor, keys: Tensor, lengths: Lengths) -> Tensor:
        sizes = tuple(nk for _, nk in lengths)
        qlen, klen = (
            torch.tensor(lengths, device="cpu", dtype=torch.int32)
            .to(x.device, non_blocking=True)
            .T
        )
        ends = qlen.cumsum(0, dtype=torch.int32)
        rows = torch.arange(x.size(0), device=x.device, dtype=torch.int32)
        runs = torch.bucketize(rows, ends, right=True)
        starts = (klen.cumsum(0, dtype=torch.int32) - klen)[runs]
        if max(sizes) <= self.topk:
            # Every visible key fits. This includes the short CP suffixes
            # whose ranks had to send index keys to peers with longer ones.
            col = torch.arange(max(sizes), device=x.device, dtype=torch.int32)
            visible = rows + 1 + (klen - ends)[runs]
            return torch.where(col < visible[:, None], col + starts[:, None], -1)

        q = self.wq_b(self.q_input_norm(x)).reshape(-1, self.heads, self.width)
        weights = self.weights_proj(x).float() * (self.heads * self.width) ** -0.5
        if q.is_cuda:
            if torch.cuda.get_device_capability(q.device)[0] == 9:
                # The Hopper indexer starts at 16 heads.
                q = F.pad(q, (0, 0, 0, 16 - self.heads))
                weights = F.pad(weights, (0, 16 - self.heads))
            selected, _ = select_indices(
                q,
                keys.contiguous(),
                weights,
                ratio=1,
                ranges=tuple((nk - nq, nk) for nq, nk in lengths),
                key_lengths=sizes,
                topk=self.topk,
            )
        else:
            # Stable sort preserves the earlier key on tied index scores.
            score = ((q.float() @ keys.float().T).relu_() * weights[:, :, None]).sum(1)
            col = torch.arange(keys.size(0))
            visible = rows + 1 + (klen - ends)[runs]
            invalid = (col < starts[:, None]) | (col >= (starts + visible)[:, None])
            order = score.masked_fill_(invalid, -torch.inf).argsort(
                descending=True, stable=True
            )
            ids = order[:, : self.topk]
            ids = ids.masked_fill(invalid.gather(1, ids), keys.size(0)).sort().values
            return torch.where(ids == keys.size(0), -1, ids).int()
        return torch.where(selected >= 0, selected + starts[:, None], -1)


class Attention(nn.Module):
    def __init__(self, config: Mistral5Config) -> None:
        super().__init__()
        h, d = config.hidden_size, config.head_dim
        self.heads = config.n_heads
        self.wq = Linear(h, self.heads * d, bias=False)
        self.wk = Linear(h, d, bias=False)
        self.wv = Linear(h, d, bias=False)
        self.wo = Linear(self.heads * d, h, bias=False)
        self.indexer = Indexer(config).requires_grad_(False)

    def forward(
        self,
        x: Tensor,
        packed: PackedDocuments | None = None,
        cp: ContextShard | None = None,
    ) -> Tensor:
        packed = context_documents(x, packed, cp)
        batch, local, _ = x.shape
        width = cp.global_length if cp else local
        docs = packed.physical_lengths if packed else (width,)
        q, k, v = project_attention_qkv(x, (self.wq, self.wk, self.wv))
        q = q.reshape(batch * local, self.heads, -1)
        kv = torch.cat((k, v), dim=-1)
        # Use the global lengths for this test. The wire width must agree
        # on every rank even if a local prefix needs no pruning.
        keys = (
            self.indexer.keys(x)
            if max(docs) > self.indexer.topk
            else kv[..., :0].detach()
        )
        if cp is not None and cp.group.size() > 1:
            widths = cp.widths
            zigzag = cp.sequence_layout == ContextLayout.ZIGZAG
            if zigzag:
                # Pack all rows for the single-row gather and its adjoint.
                docs *= batch
                widths = tuple(n * batch for n in widths)
                kv, keys = (t.flatten(0, 1).unsqueeze(0) for t in (kv, keys))
            regions = query_regions(
                widths, cp.group.rank(), cp.sequence_layout, docs, None
            )
            pairs = tuple(pair for _, runs in regions for pair in runs)
            kv, keys = gather_kv(
                kv.unsqueeze(2),
                keys.unsqueeze(2),
                widths,
                cp.sequence_layout,
                tuple(span for span, _ in regions),
                cp.group,
                fused=True,
                documents=docs if zigzag else None,
            )
            kv, keys = kv.squeeze(2), keys.squeeze(2)
        else:
            pairs = tuple((n, n) for n in docs)
        regions = pairs * kv.size(0)
        ids = self.indexer(x.flatten(0, 1), keys.flatten(0, 1), regions)
        out = sparse_mqa(q, kv.flatten(0, 1), ids, regions=regions)
        return self.wo(out.reshape(batch, local, -1))


def attention_flops(
    batch: FlopBatch, config: Mistral5Config, input_grad: bool, rank: int
) -> FlopCount:
    h, n, d = config.hidden_size, config.n_heads, config.head_dim
    grad = input_grad or bool(rank) or batch.train_base
    total = linear_flops(batch, n * d, h, input_grad=grad, rank=rank)
    for width in (n * d, d, d):
        total += linear_flops(batch, h, width, input_grad=input_grad, rank=rank)
    scored = sum(length * (length + 1) // 2 for length in batch.lengths)
    dropped = sum(
        extra * (extra + 1) // 2
        for length in batch.lengths
        if (extra := length - config.index_topk) > 0
    )
    work = 4 * (scored - dropped) * n * d
    index = config.index_head_dim * config.index_n_heads
    projection = h * (index + config.index_head_dim + config.index_n_heads)
    return total + FlopCount(
        forward=work + 2 * (batch.tokens * projection + scored * index),
        backward_activation=2 * work if grad and not batch.forward_only else 0,
    )
