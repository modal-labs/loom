from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..models.moe import LayerRouting


class SigmoidRouter(nn.Module):
    """Select experts with a correction bias, then normalize the unbiased scores."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        scale: float = 1.0,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden <= 0 or not 1 <= top_k <= experts:
            raise ValueError("Expected positive hidden size and 1 <= top_k <= experts")
        self.weight = nn.Parameter(
            torch.empty(experts, hidden, device=device, dtype=dtype)
        )
        nn.init.normal_(self.weight, std=hidden**-0.5)
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.top_k = top_k
        self.scale = scale

    def forward(
        self, rows: Tensor, routes: LayerRouting | None = None
    ) -> tuple[Tensor, Tensor]:
        from ..expert_balance import expert_observer
        from ..kernels.moe.routing.router import sigmoid_topk

        cached = routes.experts if routes is not None else None
        chosen, ids = sigmoid_topk(
            rows,
            self.weight,
            self.e_score_correction_bias,
            self.top_k,
            cached,
            observe=expert_observer(self) if self.training and cached is None else None,
        )
        if routes is not None and cached is None:
            # Cache only the top-k probabilities and IDs, never full scores.
            routes.experts = (chosen.detach(), ids)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, ids
