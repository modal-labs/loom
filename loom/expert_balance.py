"""Optional expert load balancing for full training."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

import torch
import torch.distributed as dist
from torch import Tensor, nn

if TYPE_CHECKING:
    from .layers.context import TokenLayout


@runtime_checkable
class BalanceableRouter(Protocol):
    """Select experts by adding a bias to probabilities in [0, 1].

    During training, pass expert_observer(self) to biased_topk to report
    the raw probabilities, cutoff and selected IDs from the same forward.
    """

    top_k: int

    # Runtime protocol checks cannot see nn.Module parameters through __getattr__.
    @property
    def router_weight(self) -> nn.Parameter: ...

    @property
    def selection_bias(self) -> nn.Parameter:
        """The frozen FP32 bias used only to choose experts."""
        ...


@dataclass(frozen=True, kw_only=True)
class ExpertBalanceConfig:
    """Expert load balancing for trainable routers with a selection bias."""

    gain: float

    def __post_init__(self) -> None:
        if not 0 < self.gain <= 1:
            raise ValueError("Expected expert balance gain in (0, 1]")

    @classmethod
    def quantile_balancing(cls, *, gain: float = 1.0) -> Self:
        """Move each selection bias toward its estimated load-balancing quantile.

        A gain of 1 takes the full update. Smaller values smooth it across steps.
        See Kimi K3, §2.3.3, Eq. 14 (https://arxiv.org/pdf/2607.24653#page=8).
        """
        return cls(gain=gain)


_BINS = 1000
_active: ContextVar[tuple[ExpertBalance, Tensor | None] | None] = ContextVar(
    "loom_expert_balance", default=None
)


def expert_observer(
    router: BalanceableRouter,
) -> Callable[[Tensor, Tensor, Tensor], None] | None:
    active = _active.get()
    if active is None:
        return None
    balance, mask = active
    if router not in balance._index:
        return None
    return partial(balance._record, router, mask=mask)


def align_expert_mask(layout: TokenLayout) -> None:
    """Follow the decoder's redistribution from zigzag to contiguous CP rows."""
    active = _active.get()
    if active is None or layout.plan is None:
        return
    balance, mask = active
    if mask is not None:
        _active.set((balance, layout.to_contiguous(mask[None]).flatten()))


def _range(bias: Tensor) -> tuple[Tensor, Tensor]:
    # Since scores are in [0, 1], every required bias fits in this interval.
    low = bias.amin(-1, keepdim=True) - 1
    return low, (bias.amax(-1, keepdim=True) + 1 - low) / _BINS


def _histogram_bins(bias: Tensor, scores: Tensor, cutoff: Tensor) -> Tensor:
    # Histogram the bias each expert would need to beat the (k+1)st score.
    low, width = _range(bias)
    return (cutoff - scores).sub_(low).div_(width).int().clamp_(0, _BINS - 1)


# Approximate division can move a value across a bin boundary.
_compiled_bins = torch.compile(
    _histogram_bins,
    fullgraph=True,
    dynamic=True,
    options={"eager_numerics.division_rounding": True},
)


@dataclass
class _BalanceUpdate:
    routers: Sequence[BalanceableRouter]
    biases: Tensor
    counts: Tensor

    @torch.no_grad()
    def apply(self) -> None:
        for router, bias in zip(self.routers, self.biases, strict=True):
            router.selection_bias.copy_(bias)


class ExpertBalance:
    """Pool pre-dispatch assignments over all token owners at the step boundary."""

    @classmethod
    def for_model(
        cls, model: nn.Module, config: ExpertBalanceConfig | None
    ) -> Self | None:
        """Share one accumulator across all trainable BalanceableRouter modules."""
        if config is None:
            return None
        from .optimizer.accumulation import full_fine_tuning

        if not full_fine_tuning(model):
            raise ValueError(
                "Expert balancing cannot update shared biases during LoRA training"
            )
        routers = [
            m
            for m in model.modules()
            if isinstance(m, BalanceableRouter) and m.router_weight.requires_grad
        ]
        return cls(routers, config)

    def __init__(
        self, routers: Sequence[BalanceableRouter], config: ExpertBalanceConfig
    ) -> None:
        if not routers:
            raise ValueError(
                "Expert balancing requires at least one trainable BalanceableRouter"
            )
        self._routers = routers
        self._index = {r: i for i, r in enumerate(routers)}
        experts = routers[0].selection_bias.numel()
        if any(r.selection_bias.numel() != experts for r in routers):
            raise ValueError(
                "Expert balancing requires the same expert count in each router"
            )
        if any(not 1 < r.top_k < experts for r in routers):
            raise ValueError("Expert balancing requires 1 < top_k < experts")
        if any(
            r.selection_bias.requires_grad or r.selection_bias.dtype != torch.float32
            for r in routers
        ):
            raise ValueError("Expert balancing requires a frozen FP32 correction bias")
        device = routers[0].selection_bias.device
        self._k = torch.tensor([r.top_k for r in routers], device=device)
        self._gain = config.gain
        # Per layer, pack the input count followed by each expert's
        # histogram and assignment count. One collective covers all layers.
        self._total = torch.zeros(
            len(routers), 1 + experts * (_BINS + 1), dtype=torch.int32, device=device
        )
        self._pending = torch.empty_like(self._total)
        self._stats = self._pending[:, 1:].view(len(routers), experts, _BINS + 1)
        self._one = self._total.new_ones(1)

    def collect_batch(self, batch: dict) -> AbstractContextManager[None]:
        # Count masked prompts toward expert load, excluding only padding.
        docs = batch["layout"].documents
        mask = None
        if docs.real_lengths != docs.physical_lengths:
            mask = batch["row_indices"].flatten() >= 0
        return self.collect(mask)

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
        router: BalanceableRouter,
        scores: Tensor,
        cutoff: Tensor,
        ids: Tensor,
        mask: Tensor | None,
    ) -> None:
        layer = self._index[router]
        stats = self._stats[layer]
        bin_indices = _compiled_bins if scores.is_cuda else _histogram_bins
        bins = bin_indices(router.selection_bias, scores, cutoff)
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

        bias = torch.stack([r.selection_bias for r in self._routers])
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
        gain = (tokens > 0).float().mul_(self._gain)
        return _BalanceUpdate(self._routers, bias.lerp(estimate, gain[:, None]), counts)
