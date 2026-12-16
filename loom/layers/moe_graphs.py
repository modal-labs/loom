"""Replay peer experts with fresh routes from each model's eager router."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from ..hardware import training_gpu_family
from ..kernels.autograd import Function, FunctionCtx
from ..kernels.moe.torch_mlp import ReloadableWeight
from .adapter_routing import ExpertBatch, use_expert_batch
from .moe import MoEPlan, run_moe

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..train import TrainingConfig


def graph_capacity(tokens: int, limit: int) -> int:
    if tokens > limit:
        return tokens
    return min(limit, max(4096, 1 << (tokens - 1).bit_length()))


def validate_graph_config(model: nn.Module, config: TrainingConfig) -> None:
    """Check eligibility before sharding parameters or allocating peer buffers."""
    from ..models.base import Model
    from ..train import ActivationCheckpointing

    if not isinstance(model, Model) or not hasattr(model, "configure_expert_parallel"):
        raise ValueError("MoE CUDA graphs require a routed model")
    if (
        len(model.lora_adapters) != 1
        or model.lora_adapters[0] is None
        or model.max_lora_rank is not None
    ):
        raise ValueError("MoE CUDA graphs require one fixed LoRA")
    layout = config.parallelism
    if (
        config.ep_backend != "peer"
        or layout.ep < 2
        or layout.cp != layout.ep
        or layout.fsdp != 1
        or config.activation_checkpointing != ActivationCheckpointing.PREACT_MXFP8
        or training_gpu_family(next(model.parameters()).device) != "blackwell"
    ):
        raise ValueError(
            "MoE CUDA graphs require Blackwell, preact_mxfp8, "
            "peer EP matching CP and no FSDP"
        )


def _same_operand(a: ExpertBank, b: ExpertBank) -> bool:
    if a is b:
        return True
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        # A transposed parameter can be a fresh view on each forward.
        return a.dtype == b.dtype and a.is_set_to(b)
    if isinstance(a, ReloadableWeight) and isinstance(b, ReloadableWeight):
        # A decoder can also bind a fresh loader to the same frozen bank.
        left, right = a.dequantize, b.dequantize
        return (
            isinstance(left, partial)
            and isinstance(right, partial)
            and left.func == right.func
            and left.args == right.args
            and left.keywords == right.keywords
        )
    return False


@dataclass(frozen=True, slots=True)
class _Experts:
    """Only the operands that persist across microbatches. Never retain routes."""

    gate_up: ExpertBank
    down: ExpertBank
    gate_up_bias: Tensor | None
    down_bias: Tensor | None
    lora: tuple[Tensor, ...] | None

    def matches(self, other: _Experts) -> bool:
        # CUDA graph launches use the original pointers, including the LoRA
        # parameters, which the optimizer updates in place.
        return (
            _same_operand(self.gate_up, other.gate_up)
            and _same_operand(self.down, other.down)
            and self.gate_up_bias is other.gate_up_bias
            and self.down_bias is other.down_bias
            and (self.lora is None) == (other.lora is None)
            and all(
                a is b for a, b in zip(self.lora or (), other.lora or (), strict=True)
            )
        )


def _stage(dest: Tensor, src: Tensor) -> None:
    n = src.size(0)
    dest[:n].copy_(src)
    if n < dest.size(0):
        dest[n:].zero_()


class _Capture:
    def __init__(
        self,
        experts: _Experts,
        tokens: int,
        device: torch.device,
        topk: int,
        total_experts: int,
    ) -> None:
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.y: Tensor
        self.grads: tuple[Tensor, ...]
        self.x = torch.randn(
            tokens, experts.down.shape[1], device=device, dtype=torch.bfloat16
        ).requires_grad_()
        self.dy = torch.randn_like(self.x)
        self.ids = torch.randint(total_experts, (tokens, topk), device=device)
        self.scores = torch.rand(
            tokens, topk, device=device, dtype=torch.float32
        ).requires_grad_()


class _ReplayCtx(FunctionCtx):
    capture: _Capture
    params: tuple[Tensor, ...]
    tokens: int


class _Replay(Function):
    @staticmethod
    def forward(
        ctx: _ReplayCtx,
        capture: _Capture,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        *params: Tensor,
    ) -> Tensor:
        ctx.capture, ctx.params, ctx.tokens = capture, params, x.size(0)
        for dest, src in zip(
            (capture.x, capture.ids, capture.scores), (x, ids, scores)
        ):
            _stage(dest, src)
        capture.forward.replay()
        return capture.y[: ctx.tokens]

    @staticmethod
    def backward(
        ctx: _ReplayCtx, dy: Tensor
    ) -> tuple[None, Tensor, None, Tensor, *tuple[Tensor, ...]]:
        capture, n = ctx.capture, ctx.tokens
        _stage(capture.dy, dy)
        capture.backward.replay()
        dx, ds, *dw = capture.grads
        # AccumulateGrad can adopt the first incoming tensor as p.grad.
        grads = tuple(
            g.clone() if p.grad is None else g
            for p, g in zip(ctx.params, dw, strict=True)
        )
        return None, dx[:n], None, ds[:n], *grads


class MoEGraphs:
    """Capture each bucket after its first eager microbatch."""

    def __init__(self, limit: int = 8192) -> None:
        self.limit = limit
        self.buckets: dict[int, list[_Capture]] = {}
        self.calls: list[_Experts] = []
        self.plan: MoEPlan | None = None
        self.index: int | None = None
        self.done = torch.cuda.Event()
        self.live: Tensor | None = None
        self.capture_seconds = 0.0

    def run(
        self,
        plan: MoEPlan,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        gate_up: ExpertBank,
        down: ExpertBank,
        gate_up_bias: Tensor | None,
        down_bias: Tensor | None,
        lora: tuple[Tensor, ...] | None,
    ) -> Tensor | None:
        weights = _Experts(gate_up, down, gate_up_bias, down_bias, lora)
        if self.plan is None:
            self.plan = plan
        if self.plan is not plan or x.size(0) != self.tokens:
            raise RuntimeError(
                "MoE graph replay requires one peer plan and consistent local token counts"
            )
        i = self.index
        assert i is not None
        self.index = i + 1
        if not self.buckets:
            if any(
                isinstance(w, Tensor) and w.requires_grad
                for w in (gate_up, down, gate_up_bias, down_bias)
            ):
                raise ValueError("MoE CUDA graphs require frozen base experts")
            self.calls.append(weights)
            return None
        if i >= len(self.calls) or not self.calls[i].matches(weights):
            raise RuntimeError(
                "Expert weights or call order changed after MoE graph capture"
            )
        layers = self.buckets.get(self.capacity)
        if layers is None:
            return None
        return _Replay.apply(layers[i], x, ids, scores, *(weights.lora or ()))

    @staticmethod
    def _forward(
        plan: MoEPlan, weights: _Experts, layer: _Capture, factors: tuple[Tensor, ...]
    ) -> Tensor:
        # Establish the autograd edge before the source projection forks streams.
        return run_moe(
            plan,
            layer.x.view_as(layer.x),
            layer.ids,
            layer.scores,
            weights.gate_up,
            weights.down,
            gate_up_bias=weights.gate_up_bias,
            down_bias=weights.down_bias,
            lora=factors or None,
        )

    @torch.enable_grad()
    def capture(self) -> None:
        plan = self.plan
        if plan is None or plan._peer is None or plan.group is None:
            raise ValueError("MoE CUDA graphs require the shared peer expert backend")
        peer = plan._peer
        start = perf_counter()
        n = self.capacity
        rng = peer.rounding_rng
        device = rng.device
        if self.live is None:
            self.live = torch.empty((), device=device, dtype=torch.long)
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        cursor = rng.state_dict()
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with torch.cuda.stream(stream), torch.random.fork_rng(devices=[device]):
                self.live.fill_(n)
                batch = ExpertBatch(plan.group, n, (0,), live_tokens=self.live)
                with use_expert_batch(batch):
                    layers = self._capture(plan, n, pool, stream)
            stream.synchronize()
        finally:
            rng.load_state_dict(cursor)
        self.buckets[n] = layers
        self.capture_seconds += perf_counter() - start

    def _capture(
        self,
        plan: MoEPlan,
        n: int,
        pool: torch.cuda._POOL_HANDLE,
        stream: torch.cuda.Stream,
    ) -> list[_Capture]:
        peer = plan._peer
        assert peer is not None and plan.group is not None
        layers = []
        factors = []
        for weights in self.calls:
            layer = _Capture(
                weights,
                n,
                peer.rounding_rng.device,
                peer.topk,
                peer.experts_per_rank * plan.group.size(),
            )
            layers.append(layer)
            # Fresh leaves isolate capture from eager autograd, not the optimizer's storage.
            params = tuple(p.detach().requires_grad_() for p in weights.lora or ())
            factors.append(params)
            # Compile the shape and grow any peer scratch before capture.
            y = self._forward(plan, weights, layer, params)
            torch.autograd.grad(y, (layer.x, layer.scores, *params), layer.dy)
        del y

        for weights, layer, params in zip(self.calls, layers, factors, strict=True):
            with torch.cuda.graph(layer.forward, pool=pool, stream=stream):
                layer.y = self._forward(plan, weights, layer, params)

        for layer, params in zip(reversed(layers), reversed(factors), strict=True):
            with torch.cuda.graph(layer.backward, pool=pool, stream=stream):
                layer.grads = torch.autograd.grad(
                    layer.y, (layer.x, layer.scores, *params), layer.dy
                )
            layer.y = layer.y.detach()
        return layers

    @contextmanager
    def activate(self, tokens: int) -> Generator[None]:
        if self.index is not None:
            raise RuntimeError("Complete MoE backward before the next graphed forward")
        self.done.wait()
        try:
            if tokens > self.limit:
                yield
                return
            self.tokens = tokens
            self.capacity = graph_capacity(tokens, self.limit)
            self.index = 0
            if self.live is not None:
                self.live.fill_(tokens)
            yield
            if self.index != len(self.calls):
                raise RuntimeError("MoE call count changed after capture")
            if self.calls and self.capacity not in self.buckets:
                self.capture()
        except BaseException:
            if not self.buckets:
                self.calls.clear()
                self.plan = None
            raise
        finally:
            self.done.record()
            self.index = None

    def close(self) -> None:
        if self.buckets:
            assert self.live is not None
            torch.cuda.synchronize(self.live.device)
        for layers in self.buckets.values():
            for layer in layers:
                layer.forward.reset()
                layer.backward.reset()
        self.buckets.clear()
        self.calls.clear()
        self.plan = None
        self.live = None
