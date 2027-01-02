"""Optional expert load balancing for full training."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

import torch
import torch.distributed as dist
from torch import Tensor, nn

if TYPE_CHECKING:
    from .layers.context import TokenLayout


@runtime_checkable
class BalanceableRouter(Protocol):
    """Report the bias-corrected scores and selected IDs to record_experts.

    The selection bias is frozen FP32 and does not contribute to mixture weights.
    """

    top_k: int

    @property
    def balance_is_trainable(self) -> bool: ...

    @property
    def balance_selection_bias(self) -> nn.Parameter: ...


def balanceable_routers(
    model: nn.Module, *, is_trainable: bool | None = None
) -> list[BalanceableRouter]:
    return [
        m
        for m in model.modules()
        if isinstance(m, BalanceableRouter)
        and (is_trainable is None or m.balance_is_trainable == is_trainable)
    ]


_DEFAULT_GAIN = 1.0
_DEFAULT_BINS = 1000


@dataclass(frozen=True, kw_only=True)
class ExpertBalanceConfig:
    """Expert load balancing for trainable routers with a selection bias."""

    gain: float = _DEFAULT_GAIN
    bins: int = _DEFAULT_BINS

    def __post_init__(self) -> None:
        if not 0 < self.gain <= 1:
            raise ValueError("Expected expert balance gain in (0, 1]")
        if not isinstance(self.bins, int) or self.bins < 2:
            raise ValueError("Expected at least two histogram bins")

    @classmethod
    def quantile_balancing(
        cls, *, gain: float = _DEFAULT_GAIN, bins: int = _DEFAULT_BINS
    ) -> Self:
        """Move each selection bias toward its estimated load-balancing quantile.

        A gain of 1 takes the full update. Smaller values smooth it across steps.
        More bins improve resolution and increase memory and all-reduce size.
        See Kimi K3, §2.3.3, Eq. 14 (https://arxiv.org/pdf/2607.24653#page=8).
        """
        return cls(gain=gain, bins=bins)


_active: ContextVar[tuple[ExpertBalance, Tensor | None] | None] = ContextVar(
    "loom_expert_balance", default=None
)


def record_experts(
    router: BalanceableRouter, scores: Tensor | None, ids: Tensor
) -> None:
    """Record the scores used for top-k selection on the original forward."""
    active = _active.get()
    if active is None or scores is None:
        return
    balance, mask = active
    if (layer := balance._index.get(router)) is not None:
        balance._record(layer, scores, ids, mask)


def align_expert_mask(layout: TokenLayout) -> None:
    """Follow the decoder's redistribution from zigzag to contiguous CP rows."""
    active = _active.get()
    if active is None or layout.plan is None:
        return
    balance, mask = active
    if mask is not None:
        _active.set((balance, layout.to_contiguous(mask[None]).flatten()))


def _histogram_bins(scores: Tensor, ids: Tensor, bins: int) -> Tensor:
    # Mask the actual winners to preserve top-k tie breaking. Each expert
    # needs this much additional bias to beat the best rejected score.
    selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
    cutoff = scores.masked_fill(selected, -torch.inf).amax(-1, keepdim=True)
    gap = cutoff - scores
    # Fixed bins across ranks, narrow near zero and wider for large gaps.
    scaled = gap / (1 + gap.abs())
    return ((scaled + 1) * (bins / 2)).int().clamp_(0, bins - 1)


def _estimate(
    total: Tensor, k: Tensor, quantile: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    hist, counts = total[..., :-1], total[..., -1].contiguous()
    cdf = hist.cumsum(-1, dtype=torch.int32)
    # Every real input contributes one histogram entry to every expert.
    tokens = cdf[:, 0, -1]
    valid = (cdf[:, :, -1] == tokens[:, None]).all()
    valid = valid & (counts.sum(-1) == tokens * k).all()

    # Interpolate within the bin containing the k/E quantile. Exclude the
    # final boundary to keep the gather in bounds even for invalid totals.
    target = (tokens * quantile)[:, None, None]
    index = (cdf[..., :-1] < target).sum(-1, keepdim=True)
    count = hist.gather(-1, index)
    before = cdf.gather(-1, index) - count
    fraction = (target - before) / count.clamp_min(1)
    # Invert the bin mapping, capping the tails half a bin from infinity.
    half = hist.size(-1) / 2
    offset = (index + fraction).squeeze(-1) - half
    delta = offset / (half - offset.abs()).clamp_min(0.5)
    return valid, counts, delta.masked_fill_(tokens[:, None] == 0, 0)


# Approximate division can move a value across a bin boundary.
_compile = torch.compile(
    fullgraph=True,
    dynamic=True,
    options={"emulate_precision_casts": True, "eager_numerics.division_rounding": True},
)
_compiled_bins = _compile(_histogram_bins)
_compiled_estimate = _compile(_estimate)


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
        return cls(balanceable_routers(model, is_trainable=True), config)

    def __init__(
        self, routers: Sequence[BalanceableRouter], config: ExpertBalanceConfig
    ) -> None:
        if not routers:
            raise ValueError("Expert balancing requires a trainable BalanceableRouter")
        experts = routers[0].balance_selection_bias.numel()
        for router in routers:
            bias = router.balance_selection_bias
            if bias.shape != (experts,):
                raise ValueError("All routers must have the same number of experts")
            if bias.requires_grad or bias.dtype != torch.float32:
                raise ValueError("Expected a frozen FP32 selection bias")
            if not 1 < router.top_k < experts:
                raise ValueError("Expert balancing requires 1 < top_k < experts")
        self._routers = routers
        self._index = {r: i for i, r in enumerate(routers)}
        device = routers[0].balance_selection_bias.device
        self._k = torch.tensor([r.top_k for r in routers], device=device)
        # Compute once in eager mode to preserve FP32 division by the expert count.
        self._quantile = self._k.float() / experts
        self._gain = config.gain
        # One collective covers every layer. Each expert's last bin holds
        # its assignment count, the rest form its threshold histogram.
        self._total = torch.zeros(
            len(routers), experts, config.bins + 1, dtype=torch.int32, device=device
        )
        self._pending = torch.empty_like(self._total)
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
        self, layer: int, scores: Tensor, ids: Tensor, mask: Tensor | None
    ) -> None:
        stats = self._pending[layer]
        scores = scores.reshape(-1, scores.size(-1))
        ids = ids.reshape(-1, ids.size(-1))
        bin_indices = _compiled_bins if scores.is_cuda else _histogram_bins
        bins = bin_indices(scores, ids, stats.size(1) - 1)
        valid = self._one if mask is None else mask
        stats[:, :-1].scatter_add_(1, bins.T, valid.expand_as(bins.T))
        stats[:, -1].scatter_add_(
            0, ids.flatten(), valid[:, None].expand_as(ids).flatten()
        )

    def clear(self) -> None:
        self._total.zero_()

    @contextmanager
    def update(self, group: dist.ProcessGroup | None) -> Generator[Tensor]:
        """Validate counts before optimizer.step() and commit only on success."""
        if group is not None:
            dist.all_reduce(self._total, group=group)
        estimate = _compiled_estimate if self._total.is_cuda else _estimate
        valid, counts, delta = estimate(self._total, self._k, self._quantile)
        if not valid:
            raise RuntimeError(
                "Router histograms or assignments disagree with token counts"
            )
        # Only relative scores matter. Keep the eager reduction order.
        delta -= delta.mean(-1, keepdim=True)
        yield counts
        biases: list[Tensor] = [r.balance_selection_bias for r in self._routers]
        torch._foreach_add_(biases, delta.unbind(), alpha=self._gain)
