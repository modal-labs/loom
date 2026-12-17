"""Document-local DeepSeek Engram lookups from a shared MXFP8 host table."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from loom.kernels.attention.cp_exchange import left_halo
from loom.layers.context import SegmentedShard
from loom.layers.host_embedding import MXFP8Embedding

if TYPE_CHECKING:
    from loom.parallelism import ContextShard

    from .checkpoint import DeepseekV41Config


@lru_cache(maxsize=2)
def _compressed_tokens(path: Path) -> tuple[Tensor, int]:
    """Assign normalized strings IDs in vocabulary order, preserving byte tokens."""
    from tokenizers import Regex, Tokenizer, normalizers

    tokenizer = Tokenizer.from_file(str(path))
    normalize = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        ]
    )
    vocabulary: dict[str, int] = {}
    ids = []
    for i in range(tokenizer.get_vocab_size()):
        raw = tokenizer.decode([i], skip_special_tokens=False)
        if "\ufffd" in raw:
            key = tokenizer.id_to_token(i)
            assert key is not None
        else:
            text = normalize.normalize_str(raw)
            # Keep pure whitespace distinct from tokens stripped to nothing.
            key = text.strip() or (" " if text == " " else raw)
        ids.append(vocabulary.setdefault(key, len(vocabulary)))
    return torch.tensor(ids, device="cpu"), len(vocabulary)


def _inject(
    x: Tensor,
    kv: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    eps: float,
    image_mask: Tensor | None = None,
) -> Tensor:
    """Each residual stream has a separate key and shares the value."""
    dim = x.size(-1)
    key = kv[..., :-dim].view_as(x).float()
    value = kv[..., -dim:].float()
    h = x.float()
    weights = q_weight.float() * k_weight.float()
    inv = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    score = (h * weights * key).sum(-1) * inv * dim**-0.5
    gate = torch.copysign(score.abs().clamp_min(1e-6).sqrt(), score).sigmoid()
    if image_mask is not None:
        gate = gate.masked_fill(image_mask.unsqueeze(-1), 0)
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


_compiled_inject = torch.compile(_inject, fullgraph=True, dynamic=True)


class Engram(nn.Module):
    token_map: Tensor
    primes: Tensor
    offsets: Tensor
    multipliers: Tensor

    def __init__(self, config: DeepseekV41Config, layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.index = config.engram_layer_ids.index(layer_id)
        self.embed = MXFP8Embedding(
            config.engram_num_embeddings[self.index], config.engram_head_dim
        )
        channels = config.engram_n_heads * (config.engram_max_ngram_size - 1)
        self.wkv = nn.Linear(
            channels * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            bias=False,
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))

    def prepare_host(self, directory: Path, device: torch.device) -> None:
        """Build the GPU hash state and allocate shared storage before loading."""
        self._prepare_hash(directory, device)
        self.embed.prepare_host(device)

    def _prepare_hash(self, directory: Path, device: torch.device) -> None:
        from sympy import nextprime

        c = self.config
        mapping, size = _compressed_tokens(directory / "tokenizer.json")
        if mapping.numel() != c.vocab_size or size != c.engram_compressed_vocab_size:
            raise ValueError("DeepSeek Engram tokenizer vocabulary mismatch")
        self.pad = int(mapping[c.engram_pad_token_id])
        self.register_buffer("token_map", mapping.to(device), persistent=False)
        # Each (layer, n-gram length, head) consumes the next unused prime.
        count = c.engram_n_heads * (c.engram_max_ngram_size - 1)
        prime = c.engram_vocab_size - 1
        buckets = []
        for _ in range((self.index + 1) * count):
            prime = int(nextprime(prime))
            buckets.append(prime)
        buckets = buckets[-count:]
        if sum(buckets) != self.embed.weight.size(0):
            raise ValueError("DeepSeek Engram bucket sizes do not cover the checkpoint")
        sizes = torch.tensor(buckets, device=device)
        self.register_buffer(
            "primes", sizes.view(-1, c.engram_n_heads), persistent=False
        )
        self.register_buffer("offsets", sizes.cumsum(0) - sizes, persistent=False)
        rng = np.random.default_rng(10007 * self.layer_id)
        factors = rng.integers(
            0,
            np.iinfo(np.int64).max // size // 2,
            c.engram_max_ngram_size,
            dtype=np.int64,
        )
        self.register_buffer(
            "multipliers",
            torch.tensor(2 * factors + 1, device=device),
            persistent=False,
        )

    @torch.no_grad()
    def hash_ids(
        self,
        ids: Tensor,
        positions: Tensor,
        context_parallel: ContextShard | None = None,
        image_mask: Tensor | None = None,
    ) -> Tensor:
        if isinstance(context_parallel, SegmentedShard):
            # Carry each n-gram history across ranks within its own document.
            rows = []
            start = 0
            for shard in context_parallel.parts:
                end = start + shard.position_ids.size(1)
                mask = image_mask[:, start:end] if image_mask is not None else None
                rows.append(
                    self.hash_ids(ids[:, start:end], shard.position_ids, shard, mask)
                )
                start = end
            return torch.cat(rows, dim=1)
        tokens = self.token_map[ids]
        # Carry the image boundary through the halo, including when an image
        # ends exactly at the start of another context rank's text.
        if image_mask is not None:
            tokens = tokens.masked_fill(image_mask, -1)
        n = self.config.engram_max_ngram_size - 1
        prefix = left_halo(tokens, n, context_parallel)
        if prefix is None:
            prefix = tokens.new_full((tokens.size(0), n), self.pad)
        history = torch.cat((prefix, tokens), 1)
        blocked = image_mask
        current = tokens if blocked is None else tokens.masked_fill(blocked, self.pad)
        rolling = current * self.multipliers[0]
        hashes = []
        for delay in range(1, n + 1):
            # Discard halo tokens across document boundaries.
            previous = history[:, n - delay : -delay]
            discard = positions < delay
            if blocked is not None:
                blocked = blocked | (previous == -1)
                discard = discard | blocked
            previous = previous.masked_fill(discard, self.pad)
            rolling = rolling ^ (previous * self.multipliers[delay])
            hashes.append(rolling)
        rows = torch.stack(hashes, -1).unsqueeze(-1) % self.primes
        return rows.flatten(-2) + self.offsets

    def forward(
        self,
        x: Tensor,
        input_ids: Tensor,
        positions: Tensor,
        context_parallel: ContextShard | None = None,
        image_mask: Tensor | None = None,
    ) -> Tensor:
        rows = self.hash_ids(input_ids, positions, context_parallel, image_mask)
        kv = self.wkv(self.embed(rows).flatten(-2))
        return _compiled_inject(
            x, kv, self.q_weight, self.k_weight, self.config.rms_norm_eps, image_mask
        )
