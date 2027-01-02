"""Trainable sigmoid routing with auxiliary-loss-free quantile balancing."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Self

import torch
import torch.distributed as dist
from torch import Tensor, nn

_BINS = 1000
_active: ContextVar[tuple[RouterBalance, Tensor | None] | None] = ContextVar(
    "loom_router_balance", default=None
)


def _range(bias: Tensor) -> tuple[Tensor, Tensor]:
    # Since scores are in [0, 1], every required bias fits in this interval.
    low = bias.amin(-1, keepdim=True) - 1
    return low, (bias.amax(-1, keepdim=True) + 1 - low) / _BINS


class QuantileRouter(nn.Module):
    """Select experts by corrected sigmoid score and weight by raw affinity.

    Loom's Trainer adjusts the selection bias once per successful training
    step. The gain interpolates toward a balanced assignment. No bias or
    histogram update affects the current batch's predictions.

    See Kimi K3, §2.3.3 (Quantile Balancing).
    https://arxiv.org/pdf/2607.24653#page=8
    """

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        *,
        gain: float = 0.1,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden <= 0 or not 1 < top_k < experts:
            raise ValueError("Expected positive hidden size and 1 < top_k < experts")
        if not 0 < gain <= 1:
            raise ValueError("Expected router gain in (0, 1]")
        self.top_k = top_k
        self.gain = gain
        self.weight = nn.Parameter(
            torch.empty(experts, hidden, device=device, dtype=dtype)
        )
        nn.init.normal_(self.weight, std=hidden**-0.5)
        self.e_score_correction_bias = nn.Buffer(
            torch.zeros(experts, dtype=torch.float32, device=device)
        )

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        # A model-wide precision conversion must not round the running bias.
        bias = self.e_score_correction_bias
        super()._apply(fn, recurse)
        if self.e_score_correction_bias.dtype != torch.float32:
            self.e_score_correction_bias = bias.to(self.weight.device)
        return self

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        from ..kernels.moe.routing.router import gather_scores, router_projection

        if rows.ndim != 2 or rows.size(1) != self.weight.size(1):
            raise ValueError("Expected router input [tokens, hidden]")
        scores = router_projection(rows, self.weight).sigmoid()
        # Break ties by expert ID, independent of batch size and replay.
        ranked, order = (scores.detach() + self.e_score_correction_bias).sort(
            descending=True, stable=True
        )
        ids = order[:, : self.top_k].contiguous()
        active = _active.get()
        if active is not None and self.training:
            balance, mask = active
            # Release both full sort outputs before binning every score.
            cutoff = ranked[:, self.top_k : self.top_k + 1].contiguous()
            del ranked, order
            balance._record(self, scores, cutoff, ids, mask)
        chosen = gather_scores(scores, ids)
        return chosen / chosen.sum(-1, keepdim=True).clamp_min(1e-20), ids


@dataclass
class _BalanceUpdate:
    routers: list[QuantileRouter]
    biases: Tensor
    counts: Tensor

    def apply(self) -> None:
        for router, bias in zip(self.routers, self.biases, strict=True):
            router.e_score_correction_bias.copy_(bias)


class RouterBalance:
    """Pool pre-dispatch assignments over all token owners at the step boundary."""

    @classmethod
    def for_model(cls, model: nn.Module) -> Self | None:
        """Share one accumulator across the model's trainable quantile routers."""
        routers = [
            m
            for m in model.modules()
            if isinstance(m, QuantileRouter) and m.weight.requires_grad
        ]
        return cls(routers) if routers else None

    def __init__(self, routers: list[QuantileRouter]) -> None:
        if not routers:
            raise ValueError("Expected at least one quantile router")
        self._routers = routers
        self._index = {r: i for i, r in enumerate(routers)}
        experts = routers[0].e_score_correction_bias.numel()
        if any(r.e_score_correction_bias.numel() != experts for r in routers):
            raise ValueError("Quantile routers must have the same number of experts")
        device = routers[0].e_score_correction_bias.device
        self._k = torch.tensor([r.top_k for r in routers], device=device)
        self._gain = torch.tensor(
            [r.gain for r in routers], dtype=torch.float32, device=device
        )
        # Per layer, pack the input count followed by each expert's
        # histogram and assignment count. One collective covers all layers.
        self._total = torch.zeros(
            len(routers), 1 + experts * (_BINS + 1), dtype=torch.int32, device=device
        )
        self._pending = torch.empty_like(self._total)
        self._stats = self._pending[:, 1:].view(len(routers), experts, _BINS + 1)
        self._one = self._total.new_ones(1)

    @contextmanager
    def collect(self, mask: Tensor | None) -> Generator[None]:
        """Enter only for original forwards, never checkpoint recomputation."""
        self._pending.zero_()
        token = _active.set((self, mask.int() if mask is not None else None))
        try:
            yield
        finally:
            _active.reset(token)

    def accumulate(self) -> None:
        """Count this microbatch only once its backward pass has succeeded."""
        self._total.add_(self._pending)

    @torch.no_grad()
    def _record(
        self,
        router: QuantileRouter,
        scores: Tensor,
        cutoff: Tensor,
        ids: Tensor,
        mask: Tensor | None,
    ) -> None:
        layer = self._index.get(router)
        if layer is None:
            return
        stats = self._stats[layer]
        # The (k+1)st corrected score is the boundary a candidate must beat.
        # Histogram the bias required to reach it for every expert and token.
        low, width = _range(router.e_score_correction_bias)
        bins = (cutoff - scores).sub_(low).div_(width).int().clamp_(0, _BINS - 1)
        valid = self._one if mask is None else mask
        self._pending[layer, 0].add_(len(scores) if mask is None else mask.sum())
        stats[:, :-1].scatter_add_(1, bins.T, valid.expand_as(bins.T))
        stats[:, -1].scatter_add_(
            0, ids.flatten(), valid[:, None].expand_as(ids).flatten()
        )

    def clear(self) -> None:
        self._total.zero_()

    @torch.no_grad()
    def prepare(self, group: dist.ProcessGroup | None) -> _BalanceUpdate:
        """Reduce once per step. Trainer clears the totals even if the step fails."""
        if group is not None:
            dist.all_reduce(self._total, group=group)
        tokens = self._total[:, 0]
        stats = self._total[:, 1:].view_as(self._stats)
        hist, counts = stats[:, :, :-1], stats[:, :, -1].contiguous()
        cdf = hist.cumsum(-1, dtype=torch.int32)
        valid = (cdf[:, :, -1] == tokens[:, None]).all()
        if not (valid & (counts.sum(-1) == tokens * self._k).all()):
            raise RuntimeError(
                "Router histograms or assignments disagree with token counts"
            )

        bias = torch.stack([r.e_score_correction_bias for r in self._routers])
        low, width = _range(bias)
        # Interpolate within the bin containing the k/E quantile. Only
        # relative biases matter, so keep the new estimate centered.
        target = (tokens * (self._k.float() / bias.size(1)))[:, None, None]
        index = (cdf < target).sum(-1, keepdim=True)
        count = hist.gather(-1, index)
        before = cdf.gather(-1, index) - count
        fraction = (target - before) / count.clamp_min(1)
        estimate = low + width * (index + fraction).squeeze(-1)
        estimate -= estimate.mean(-1, keepdim=True)
        gain = self._gain * (tokens > 0)
        return _BalanceUpdate(self._routers, bias.lerp(estimate, gain[:, None]), counts)
