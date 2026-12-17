"""Document-local Qwen4 per-layer embeddings and dilated causal filtering."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextNGramEmbedding,
    Qwen4ExpTextRMSNorm,
)

from loom.kernels.attention.cp_exchange import left_halo
from loom.layers.context import SegmentedShard, contiguous_context

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.parallelism import ContextShard


@torch.no_grad()
def _hash(
    table: Qwen4ExpTextNGramEmbedding,
    ids: Tensor,
    positions: Tensor,
    context_parallel: ContextShard | None,
) -> Tensor:
    # Only the preceding n-1 IDs are needed, even for a split document.
    n, eos = table.context_len, table.eos_token_id
    assert eos is not None
    ids = ids.long()
    prefix = left_halo(ids, n, context_parallel)
    if prefix is None:
        prefix = ids.new_full((ids.size(0), n), eos)
    history = torch.cat((prefix, ids), dim=1)
    mixed = ids * table.layer_multipliers[0]
    live = positions > 0
    hashes = []
    for delay in range(1, n + 1):
        token = history[:, n - delay : -delay]
        live = live & (positions >= delay) & (token != eos)
        mixed = mixed ^ (token.masked_fill(~live, eos) * table.layer_multipliers[delay])
        hashes.append(mixed)
    # Each n-gram has several independent prime-sized embedding tables.
    sizes = table.ngram_heads_vocab_sizes.view(n, -1)
    rows = torch.stack(hashes, -1).unsqueeze(-1) % sizes
    return rows.flatten(-2) + table.ngram_heads_offsets


def _filter(
    signal: Tensor, positions: Tensor, taps: Tensor, dilation: int, length: int
) -> Tensor:
    # The kernel is stored oldest tap first. A new document zeroes its
    # history, including history received from a preceding CP rank.
    out = torch.zeros_like(signal[:, :length], dtype=torch.float32)
    for i in range(taps.size(-1)):
        delay = dilation * (taps.size(-1) - i - 1)
        rows = signal[:, i * dilation : i * dilation + length]
        part = rows.float() * taps[:, 0, i].float()
        out = out + torch.where((positions >= delay).unsqueeze(-1), part, 0.0)
    return F.silu(out.to(signal.dtype))


_compiled_filter = torch.compile(
    _filter, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class PLE(nn.Module):
    def __init__(self, config: Qwen4ExpTextConfig) -> None:
        super().__init__()
        dim = config.ple_embed_dim
        if not dim or not config.ple_layer_ids or len(config.ple_layer_ids) != 1:
            raise ValueError("Qwen4 requires exactly one n-gram embedding layer")
        self.width = config.hidden_size
        total = config.hc_count * self.width
        self.ple_embedding = Qwen4ExpTextNGramEmbedding(
            config, dim, config.ple_layer_ids[0] - 1
        )
        self.key_proj = nn.Linear(dim, total, bias=False)
        self.value_proj = nn.Linear(dim, self.width, bias=False)
        self.norm_key = Qwen4ExpTextRMSNorm(total, self.width, config.rms_norm_eps)
        self.norm_query = Qwen4ExpTextRMSNorm(total, self.width, config.rms_norm_eps)
        self.norm_conv = Qwen4ExpTextRMSNorm(total, self.width, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            total,
            total,
            config.ple_conv_kernel_size,
            groups=total,
            bias=False,
            dilation=config.ngram_size,
        )

    def forward(
        self,
        hidden: Tensor,
        input_ids: Tensor,
        positions: Tensor,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        # The n-gram hash and dilated filter both consume left halos.
        with contiguous_context(context_parallel) as layout:
            cp = layout.shard
            hidden = layout.to_contiguous(hidden)
            input_ids = layout.to_contiguous(input_ids)
            if isinstance(cp, SegmentedShard):
                # Both histories must start at the preceding rank's slice
                # of this document, even for a sub-shard shorter than a tap.
                widths = [part.position_ids.size(1) for part in cp.parts]
                parts = zip(
                    hidden.split(widths, 1),
                    input_ids.split(widths, 1),
                    cp.parts,
                    strict=True,
                )
                out = torch.cat(
                    [
                        self._embed(x, ids, part.position_ids, part)
                        for x, ids, part in parts
                    ],
                    dim=1,
                )
            else:
                out = self._embed(
                    hidden,
                    input_ids,
                    cp.position_ids if cp is not None else positions,
                    cp,
                )
            return layout.restore(out)

    def _embed(
        self,
        hidden: Tensor,
        input_ids: Tensor,
        positions: Tensor,
        context_parallel: ContextShard | None,
    ) -> Tensor:
        indices = _hash(self.ple_embedding, input_ids, positions, context_parallel)
        table = self.ple_embedding.ngram_embedding
        if indices.is_cuda:
            from loom.kernels.host_embedding import host_embedding

            features = host_embedding(table.weight, indices)
        else:
            features = table(indices)
        features = features.flatten(-2)
        # A signed square root softens each stream's key/query score before gating.
        key = self.norm_key(self.key_proj(features))
        dot = (key * self.norm_query(hidden)).unflatten(-1, (-1, self.width)).sum(-1)
        score = dot / (self.width**0.5)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        values = (gate.unsqueeze(-1) * self.value_proj(features).unsqueeze(-2)).flatten(
            -2
        )

        signal = self.norm_conv(values)
        dilation = self.conv1d.dilation[0]
        size = dilation * (self.conv1d.kernel_size[0] - 1)
        halo = left_halo(signal, size, context_parallel)
        if halo is None:
            halo = signal.new_zeros(signal.size(0), size, signal.size(-1))
        convolve = _compiled_filter if hidden.is_cuda else _filter
        return values + convolve(
            torch.cat((halo, signal), dim=1),
            positions,
            self.conv1d.weight,
            dilation,
            hidden.size(1),
        )
