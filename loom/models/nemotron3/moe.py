"""Squared-ReLU experts with optional projections into and out of a latent space."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom.kernels.moe.grouped_linear import grouped_linear
from loom.kernels.moe.router import sigmoid_topk
from loom.kernels.moe.torch_mlp import ReloadableWeight, reference_projection
from loom.layers.adapter_routing import checkpoint_adapter_context
from loom.layers.linear import Linear
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.layers.relu2_mlp import relu2_mlp, saved_preactivation
from loom.numerics import DType

from ..moe import ExpertBank, LayerRouting

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from .checkpoint import Nemotron3Config


class MLP(nn.Module):
    save_preactivation: DType | None = None

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.up_proj = Linear(hidden, intermediate, bias=False)
        self.down_proj = Linear(intermediate, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return relu2_mlp(
            x,
            self.up_proj,
            self.down_proj,
            save_preactivation=self.save_preactivation,
        )


def _expert_mlp(
    rows: Tensor,
    ends: Tensor,
    up: Tensor | ReloadableWeight,
    down: Tensor | ReloadableWeight,
    *,
    lora: tuple[Tensor, ...] | None,
    shared_reduced: Tensor | None,
    save_preactivation: DType | None,
    adapter_ends: Tensor | None = None,
    activation: str,
) -> Tensor:
    """Project sorted rows, grouping adapter factors by (expert, adapter).

    The plan's gated activation does not apply. Both banks go through
    reference_projection, so EP may hand them over as reloadable weights.
    """
    pre = reference_projection(rows, up, ends)
    down_a = down_b = None
    offsets = ends
    if lora is not None:
        _, up_b, down_a, down_b = lora
        assert shared_reduced is not None
        if adapter_ends is not None:
            up_b = up_b.transpose(0, 1).flatten(0, 1)
            down_a = down_a.transpose(0, 1).flatten(0, 1)
            down_b = (
                down_b.unsqueeze(0).expand(ends.numel(), *down_b.shape).flatten(0, 1)
            )
            offsets = adapter_ends
        pre = pre + grouped_linear(shared_reduced, up_b, offsets)
    if pre.is_cuda and pre.dtype == torch.bfloat16 and pre.size(0):
        from loom.kernels.relu2_mlp import relu2

        act, low = relu2(
            pre,
            saved_preactivation(pre, save_preactivation),
            down_a=down_a,
            ends=offsets if down_a is not None else None,
        )
    else:
        act = pre.relu().square()
        low = grouped_linear(act, down_a, offsets) if down_a is not None else None
    y = reference_projection(act, down, ends)
    if low is None or down_b is None:
        return y
    if adapter_ends is not None:
        return y + grouped_linear(low, down_b, offsets)
    return y + F.linear(low, down_b.to(low.dtype))


def expert_plan(
    device: torch.device,
    *,
    group: ProcessGroup | None = None,
    backend: str = "auto",
    save_preactivation: DType | None = None,
    peer: MoEWorkspace | None = None,
) -> MoEPlan:
    return build_moe_plan(
        device,
        group=group,
        backend=backend,
        local_mlp=partial(_expert_mlp, save_preactivation=save_preactivation),
        local_mlp_reloads_frozen=True,
        peer=peer,
        save_preactivation=None,
    )


class Experts(ExpertBank):
    weight_names = ("up_proj", "down_proj")
    gated = False

    def __init__(
        self, c: Nemotron3Config, expert_range: tuple[int, int] | None
    ) -> None:
        hidden = c.moe_latent_size or c.hidden_size
        super().__init__(
            hidden, c.moe_intermediate_size, c.n_routed_experts, expert_range
        )
        start, stop = self.expert_range
        self.up_proj = nn.Parameter(
            torch.empty(stop - start, self.intermediate_size, hidden)
        )
        self.down_proj = nn.Parameter(
            torch.empty(stop - start, hidden, self.intermediate_size)
        )
        nn.init.normal_(self.up_proj, std=hidden**-0.5)
        nn.init.normal_(self.down_proj, std=self.intermediate_size**-0.5)

    def forward(self, x: Tensor, indices: Tensor, scores: Tensor) -> Tensor:
        plan = self.moe_plan
        if plan is None:
            if self.num_experts != self.total_experts:
                raise RuntimeError(
                    "Configure expert parallelism before using sharded experts"
                )
            plan = expert_plan(x.device)
        factors, slots = (
            self.expert_lora.routed_factors(indices, plan.group)
            if self.expert_lora is not None
            else (None, None)
        )
        return run_moe(
            plan,
            x,
            indices,
            scores,
            self.up_proj,
            self.down_proj,
            lora=factors,
            adapter_slots=slots,
        )


class Router(nn.Module):
    """All released layouts use a single routing group and normalized top-k scores."""

    def __init__(self, c: Nemotron3Config) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.n_routed_experts, c.hidden_size))
        nn.init.normal_(self.weight, std=c.hidden_size**-0.5)
        self.e_score_correction_bias = nn.Buffer(
            torch.zeros(c.n_routed_experts, dtype=torch.float32)
        )
        self.top_k = c.num_experts_per_tok
        self.scale = c.routed_scaling_factor

    def forward(self, x: Tensor, routing: LayerRouting) -> tuple[Tensor, Tensor]:
        scores, ids = sigmoid_topk(
            x, self.weight, self.e_score_correction_bias, self.top_k, routing.experts
        )
        if routing.experts is None:
            routing.experts = scores.detach(), ids
        return scores / (scores.sum(-1, keepdim=True) + 1e-20) * self.scale, ids


class MoE(nn.Module):
    # Latent experts widen every token into top_k activations, far more than
    # the latent rows they read. Keep those rows and replay the routed experts.
    recompute_experts = False

    def __init__(
        self, c: Nemotron3Config, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.gate = Router(c)
        self.experts = Experts(c, expert_range)
        self.shared_experts = MLP(c.hidden_size, c.moe_shared_expert_intermediate_size)
        if c.moe_latent_size is not None:
            self.fc1_latent_proj = Linear(c.hidden_size, c.moe_latent_size, bias=False)
            self.fc2_latent_proj = Linear(c.moe_latent_size, c.hidden_size, bias=False)
        else:
            self.fc1_latent_proj = nn.Identity()
            self.fc2_latent_proj = nn.Identity()

    def forward(self, x: Tensor, routing: LayerRouting) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        latent = self.fc1_latent_proj(rows)
        if self.recompute_experts and torch.is_grad_enabled():
            latent = checkpoint(
                self.experts,
                latent,
                ids,
                scores,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=checkpoint_adapter_context,
            )
        else:
            latent = self.experts(latent, ids, scores)
        return self.fc2_latent_proj(latent).view_as(x) + self.shared_experts(x)
