from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention.flex_attention import AuxOutput, BlockMask
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.engine import PackedDocuments, _deterministic_training
from loom.parallelism import ContiguousShard

from . import attention as relative


def _dense_flex(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    score_mod: Callable[..., Tensor],
    block_mask: BlockMask,
    **kwargs: object,
) -> tuple[Tensor, AuxOutput]:
    copies = query.size(1) // key.size(1)
    scores = (
        query.float()
        @ key.float().repeat_interleave(copies, 1).mT
        * query.size(-1) ** -0.5
    )
    b, h, i, j = torch.meshgrid(
        *(torch.arange(n, device=query.device) for n in scores.shape), indexing="ij"
    )
    scores = score_mod(scores, b, h, i, j)
    scores = scores.masked_fill(~block_mask.mask_mod(b, h, i, j), float("-inf"))
    out = scores.softmax(-1) @ value.float().repeat_interleave(copies, 1)
    return out.to(query.dtype), AuxOutput(lse=scores.logsumexp(-1))


@contextmanager
def reference_attention() -> Generator[None]:
    """Evaluate the same score and mask callbacks on short CPU fixtures."""
    with patch.object(relative, "_flex", _dense_flex):
        yield


@reference_attention()
def _check_cp(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        torch.manual_seed(2)
        packed = PackedDocuments.from_lengths((5, 34, 8), "cpu")
        widths = (24, 23)
        start = sum(widths[:rank])
        owned = slice(start, start + widths[rank])
        pos = packed.position_ids
        assert dist.group.WORLD is not None
        cp = ContiguousShard(
            dist.group.WORLD, pos[:, owned], start, sum(widths), widths
        )
        inputs = tuple(
            torch.randn(1, sum(widths), h, d, requires_grad=True)
            for h, d in ((6, 8), (2, 8), (2, 8), (6, 4))
        )
        local = tuple(x[:, owned].detach().requires_grad_() for x in inputs)
        bank = torch.randn(4, 12, requires_grad=True)
        for window in (None, 9):
            expected = relative.relative_attention(*inputs, bank, pos, window=window)
            actual = relative.relative_attention(
                *local,
                bank,
                cp.position_ids,
                window=window,
                context_parallel=cp,
                documents=packed.physical_lengths,
            )
            upstream = tuple(torch.randn_like(x) for x in expected)
            grads = torch.autograd.grad(expected, (*inputs, bank), upstream)
            shard_grads = torch.autograd.grad(
                actual, (*local, bank), tuple(x[:, owned] for x in upstream)
            )
            dist.all_reduce(shard_grads[-1])
            torch.testing.assert_close(shard_grads[-1], grads[-1])
            for full, shard in zip(
                (*expected, *grads[:-1]), (*actual, *shard_grads[:-1]), strict=True
            ):
                torch.testing.assert_close(shard, full[:, owned])
    finally:
        dist.destroy_process_group()


def test_relative_attention_context_parallel(tmp_path: Path) -> None:
    run_cpu_workers(_check_cp, (tmp_path / "gloo").as_uri())


@pytest.mark.gpu(sm=(100, 103))
def test_large_relative_bias_keeps_forward_order() -> None:
    # Inkling Small fits one forward call here, but the backward bias with
    # guard rows exceeds 2^31 entries. Check the last head's final queries.
    torch.manual_seed(706)
    tokens = 21760

    def rows(heads: int, width: int) -> Tensor:
        return torch.randn(2, tokens, heads, width, device="cuda", dtype=torch.bfloat16)

    q, k, v = rows(48, 128), rows(8, 128), rows(8, 128)
    r = rows(48, 16).requires_grad_()
    bank = torch.randn(16, 1024, device="cuda", dtype=q.dtype) * 0.25

    def run(batch: slice) -> tuple[Tensor, Tensor, Tensor]:
        out, lse = relative.relative_attention(
            q[batch],
            k[batch],
            v[batch],
            r[batch],
            bank,
            torch.arange(tokens, device="cuda")[None],
            window=1024,
            documents=(tokens,),
        )
        tail = out[-1, -128:]
        (dr,) = torch.autograd.grad(tail.sum(), r)
        return tail, lse[-1, -128:], dr[-1, -128:]

    with _deterministic_training():
        out, lse, grad = run(slice(None))
        ref, logs, target = run(slice(-1, None))
    torch.testing.assert_close((out, lse), (ref, logs), rtol=0, atol=0)
    assert (grad - target).float().norm() < 0.01 * target.float().norm()


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("window", [1024, None])
@torch.no_grad()
def test_relative_attention_matches_unsplit_prefix(window: int | None) -> None:
    """Moving the CP cut must preserve both the value and sink normalizer."""
    torch.manual_seed(722)
    tokens = 2570
    packed = PackedDocuments.from_lengths((tokens,), "cuda")
    pos = packed.position_ids
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value, group.rank.return_value = 2, 1

    def rows(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = rows(1, tokens, 8, 128), rows(1, tokens, 2, 128), rows(1, tokens, 2, 128)
    r, bank = rows(1, tokens, 8, 16), rows(16, 1024) * 0.25
    reference = relative.relative_attention(
        q, k, v, r, bank, pos, window=window, documents=(tokens,)
    )
    for length in (127, 1025):
        prefix = relative.relative_attention(
            q[:, :length],
            k[:, :length],
            v[:, :length],
            r[:, :length],
            bank,
            pos[:, :length],
            window=window,
            documents=(length,),
        )
        for actual, expected in zip(prefix, reference, strict=True):
            torch.testing.assert_close(actual, expected[:, :length], rtol=0, atol=0)
    start = tokens // 2
    cp = ContiguousShard(group, pos[:, start:], start, tokens, (start, start))

    def halo(
        exchange: relative.HaloExchange, _k: Tensor, _v: Tensor
    ) -> tuple[Tensor, Tensor]:
        return k[:, start - exchange.size :], v[:, start - exchange.size :]

    with (
        patch.object(relative, "gather_kv", return_value=(k, v)),
        patch.object(
            relative.HaloExchange, "window_kv", autospec=True, side_effect=halo
        ),
    ):
        local = relative.relative_attention(
            q[:, start:],
            k[:, start:],
            v[:, start:],
            r[:, start:],
            bank,
            cp.position_ids,
            window=window,
            context_parallel=cp,
            documents=packed.physical_lengths,
        )
    for actual, expected in zip(local, reference, strict=True):
        torch.testing.assert_close(actual, expected[:, start:], rtol=0, atol=0)


@pytest.mark.gpu(sm=(90, 100, 103))
@pytest.mark.parametrize("frozen_bank", [True, False])
def test_distant_relative_attention(frozen_bank: bool) -> None:
    """The first document starts on a peer, the short middle one has no distant keys."""
    torch.manual_seed(31)
    packed = PackedDocuments.from_lengths((467, 41, 247), "cuda")
    total, prefix = packed.position_ids.size(1), 378
    pos = packed.position_ids[:, prefix:]
    local = pos.size(1)
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value, group.rank.return_value = 2, 1
    cp = ContiguousShard(group, pos, prefix, total, (prefix, local))

    def sample(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    q, r = sample(1, local, 12, 128), sample(1, local, 12, 16)
    k, v = sample(1, total, 4, 128), sample(1, total, 4, 128)
    bank = sample(16, 128) * 0.25
    if frozen_bank:
        bank = bank.detach()
    inputs = (q, k, v, r, bank)
    differentiable = inputs[:-1] if frozen_bank else inputs
    # The CPU test covers the collective. Supply its resulting KV span on one GPU.
    with (
        patch.object(relative, "gather_kv", return_value=(k, v)),
        _deterministic_training(),
    ):
        # Force one KV group per call to exercise head chunking under checkpointing.
        actual = checkpoint(
            relative.relative_attention,
            q,
            k[:, prefix:],
            v[:, prefix:],
            r,
            bank,
            pos,
            window=None,
            context_parallel=cp,
            documents=packed.physical_lengths,
            max_local_tokens=2**22,
            use_reentrant=False,
        )
        upstream = tuple(torch.randn_like(x) for x in actual)
        gradients = torch.autograd.grad(actual, differentiable, upstream)
    with reference_attention():
        expected = relative.relative_attention(
            *(x.float() for x in inputs), pos, window=None
        )
        reference = torch.autograd.grad(expected, differentiable, upstream)
    names = ("out", "lse", "dq", "dk", "dv", "dr", "dbank")
    for name, result, truth in zip(
        names[:-1] if frozen_bank else names,
        (*actual, *gradients),
        (*expected, *reference),
        strict=True,
    ):
        error = (result.float() - truth.float()).norm() / truth.float().norm()
        assert error < 0.025, f"{name} relative L2: {error.item()}"


@pytest.mark.parametrize("prefix", [0, 127])
def test_packed_block_mask_and_its_transpose(prefix: int) -> None:
    pos = torch.cat([torch.arange(n) for n in (131, 392, 103)])
    docs = pos.eq(0).cumsum(0)
    lag = pos[prefix:, None] - pos[None, :]
    valid = (lag >= 0) & (docs[prefix:, None] == docs[None, :])
    for window in (129, None):
        mask = relative._block_mask(pos[None, prefix:], window, prefix)
        allowed = valid if window is None else valid & (lag < window)
        block = mask.BLOCK_SIZE[0]
        tiles = (
            F.pad(allowed, (0, -pos.numel() % block, 0, -lag.size(0) % block))
            .unfold(0, block, block)
            .unfold(1, block, block)
            .any((-1, -2))
        )
        for counts, indices, truth in (
            (mask.kv_num_blocks, mask.kv_indices, tiles),
            (mask.q_num_blocks, mask.q_indices, tiles.T),
        ):
            assert counts is not None and indices is not None
            for i, row in enumerate(truth):
                assert (
                    indices[0, 0, i, : counts[0, 0, i]].tolist()
                    == row.nonzero().flatten().tolist()
                )
