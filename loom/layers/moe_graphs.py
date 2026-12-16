"""Replay the shared peer MoE with fresh routes from each model's router.

The first training microbatch records expert operands in execution order.
Each call owns one set of buffers shared across sizes, including when the
same weights appear twice. Each size has its own forward/backward graph
pair per call. Only one microbatch at a time may use the pool.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..kernels.autograd import Function, FunctionCtx
from ..kernels.moe.torch_mlp import ReloadableWeight
from .adapter_routing import ExpertBatch, use_expert_batch
from .moe import MoEPlan, run_moe

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..kernels.moe.native_peer import NativePeerPlan

_SPACING = 1024


def graph_capacity(tokens: int, limit: int) -> int:
    """The final bucket ends exactly at the per-rank workspace or user limit."""
    return min((tokens + _SPACING - 1) // _SPACING * _SPACING, limit)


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


def _stage(dest: Tensor, src: Tensor, capacity: int) -> None:
    n = src.size(0)
    dest[:n].copy_(src)
    if n < capacity:
        dest[n:capacity].zero_()


class MoECapture:
    """Scratch shared by all layers. Only one backward uses it at a time."""

    def __init__(self, peer: NativePeerPlan, adapted: bool) -> None:
        device = peer.rounding_rng.device
        self.live_tokens = torch.empty((), device=device, dtype=torch.long)
        self.dy = torch.ones(
            peer.tokens, peer.hidden, device=device, dtype=torch.bfloat16
        )
        self.topk = peer.topk
        if adapted:
            rows = peer.tokens * peer.topk
            self.dlow = self.dy.new_empty(peer.tokens, 2 * peer.rank)
            self.reduced = self.dlow.new_empty(rows, peer.rank)
            self.dresidual = self.dlow.new_empty(rows, peer.hidden)

    def defer_shared_gradients(
        self, low: Tensor, reduced: Tensor, residual: Tensor
    ) -> None:
        # Record the copies at the two shared linear edges during capture.
        # This works whether the peer kernel saves or recomputes W2.
        def save_gate(grad: Tensor) -> None:
            self.dlow[: grad.size(0)].copy_(grad)

        def save_down(grad: Tensor) -> None:
            self.reduced[: grad.size(0)].copy_(reduced)
            self.dresidual[: grad.size(0)].copy_(grad)

        low.register_hook(save_gate)
        residual.register_hook(save_down)

    def lora_gradients(self, x: Tensor, rank: int) -> tuple[Tensor, ...]:
        # Padding the reduction dimension can change cuBLAS's split-K order.
        # Only these two weight gradients need the original dimensions.
        n = x.size(0)
        low = self.dlow[:n].view(n, 2, -1)[:, :, :rank]
        gate, up = (low.reshape(n, -1).T @ x).float().chunk(2)
        rows = n * self.topk
        down = self.dresidual[:rows].T @ self.reduced[:rows]
        return gate, up, down[:, :rank].float()


class _LayerBuffers:
    """Static inputs, outputs and their adjoints for a single expert call."""

    def __init__(
        self, weights: _Experts, peer: NativePeerPlan, capture: MoECapture, experts: int
    ) -> None:
        self.weights = weights
        self.capture = capture
        self.inner: tuple[Tensor, ...] = ()
        self.outer: tuple[Tensor, ...] = ()
        self.factors: tuple[Tensor, ...] | None = None
        if weights.lora is not None:
            # Per-expert factors are matrices stacked along an expert axis.
            # Gate/up A and down B are ordinary matrices shared across experts.
            self.inner = tuple(p for p in weights.lora if p.ndim == 3)
            self.outer = tuple(p for p in weights.lora if p.ndim == 2)
            # Alias optimizer storage without inheriting the discovery pass's
            # AccumulateGrad nodes. Only per-expert dW runs inside the graph.
            self.factors = tuple(
                p.detach().requires_grad_(p.ndim == 3) for p in weights.lora
            )

        device = capture.live_tokens.device
        n = peer.tokens
        self.x = torch.randn(n, peer.hidden, device=device, dtype=torch.bfloat16)
        self.ids = torch.randint(experts, (n, peer.topk), device=device)
        self.scores = torch.rand(n, peer.topk, device=device, dtype=torch.float32)
        self.y = torch.empty_like(self.x)
        self.dx = torch.empty_like(self.x)
        self.ds = torch.empty_like(self.scores)
        self.dw = tuple(torch.empty_like(p) for p in self.inner)

    def forward(self, plan: MoEPlan, n: int) -> tuple[Tensor, tuple[Tensor, ...]]:
        x = self.x[:n].requires_grad_()
        scores = self.scores[:n].requires_grad_()
        w = self.weights
        # Establish x's autograd edge before source LoRA forks to its own stream.
        y = run_moe(
            plan,
            x.view_as(x),
            self.ids[:n],
            scores,
            w.gate_up,
            w.down,
            gate_up_bias=w.gate_up_bias,
            down_bias=w.down_bias,
            lora=self.factors,
        )
        inner = (p for p in self.factors or () if p.requires_grad)
        return y, (x, scores, *inner)


@dataclass(slots=True)
class _GraphPair:
    layer: _LayerBuffers
    capacity: int
    forward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    backward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)

    def __call__(self, x: Tensor, ids: Tensor, scores: Tensor) -> Tensor:
        return _Replay.apply(self, x, ids, scores, *self.layer.inner, *self.layer.outer)


class _ReplayCtx(FunctionCtx):
    graphs: _GraphPair
    tokens: int


class _Replay(Function):
    @staticmethod
    def forward(
        ctx: _ReplayCtx,
        graphs: _GraphPair,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        *params: Tensor,
    ) -> Tensor:
        ctx.graphs = graphs
        ctx.tokens = x.size(0)
        layer = graphs.layer
        n = graphs.capacity
        _stage(layer.x, x, n)
        _stage(layer.ids, ids, n)
        _stage(layer.scores, scores, n)
        graphs.forward.replay()
        return layer.y[: ctx.tokens]

    @staticmethod
    def backward(
        ctx: _ReplayCtx, dy: Tensor
    ) -> tuple[None, Tensor, None, Tensor, *tuple[Tensor, ...]]:
        graphs, n = ctx.graphs, ctx.tokens
        layer = graphs.layer
        _stage(layer.capture.dy, dy, graphs.capacity)
        graphs.backward.replay()
        # AccumulateGrad can adopt the first incoming tensor as p.grad.
        inner = tuple(
            g.clone() if p.grad is None else g
            for p, g in zip(layer.inner, layer.dw, strict=True)
        )
        outer = ()
        if layer.outer:
            outer = layer.capture.lora_gradients(layer.x[:n], layer.outer[0].size(0))
        return None, layer.dx[:n], None, layer.ds[:n], *inner, *outer


def _capture_bucket(
    plan: MoEPlan,
    layers: list[_LayerBuffers],
    n: int,
    pool: torch.cuda._POOL_HANDLE,
    stream: torch.cuda.Stream,
) -> list[_GraphPair]:
    """Capture in execution order, like make_graphed_callables.

    That helper retains independent outputs and gradients for every size.
    Copying into layer buffers here lets the pool recycle those allocations.
    """
    graphs = [_GraphPair(layer, n) for layer in layers]
    for layer in layers:
        y, inputs = layer.forward(plan, n)
        torch.autograd.grad(y, inputs, layer.capture.dy[:n])

    tape = []
    for pair in graphs:
        with torch.cuda.graph(pair.forward, pool=pool, stream=stream):
            y, inputs = pair.layer.forward(plan, n)
            pair.layer.y[:n].copy_(y.detach())
        tape.append((y, inputs))

    for pair in reversed(graphs):
        layer = pair.layer
        y, inputs = tape.pop()
        with torch.cuda.graph(pair.backward, pool=pool, stream=stream):
            grads = torch.autograd.grad(y, inputs, layer.capture.dy[:n])
            for dst, src in zip(
                (layer.dx[:n], layer.ds[:n], *layer.dw), grads, strict=True
            ):
                dst.copy_(src)
    return graphs


class MoEGraphs:
    """Own capture and replay for one model and its peer workspace."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self.buckets: dict[int, list[_GraphPair]] = {}
        self.calls: list[_Experts] = []
        self.plan: MoEPlan | None = None
        self.tokens: int | None = None
        self.done = torch.cuda.Event()
        self.live: Tensor
        self.index = 0

    def bind(self, batch: ExpertBatch) -> ExpertBatch:
        # Only the training forward owns the pool. A custom loss may invoke
        # another forward before backward starts.
        if self.tokens is not None and self.index == 0:
            return replace(batch, replay=self)
        return batch

    def next_layer(
        self,
        plan: MoEPlan,
        tokens: int,
        gate_up: ExpertBank,
        down: ExpertBank,
        gate_up_bias: Tensor | None,
        down_bias: Tensor | None,
        lora: tuple[Tensor, ...] | None,
    ) -> _GraphPair | None:
        weights = _Experts(gate_up, down, gate_up_bias, down_bias, lora)
        if self.plan is None:
            self.plan = plan
        if self.plan is not plan or tokens != self.tokens:
            raise RuntimeError(
                "MoE replay requires one peer plan and the same token count in each layer"
            )
        i = self.index
        self.index += 1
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
        return self.buckets[graph_capacity(tokens, self.max_tokens)][i]

    @torch.enable_grad()
    def _capture(self) -> None:
        plan = self.plan
        if plan is None or plan._peer is None or plan.group is None:
            raise ValueError("MoE CUDA graphs require the shared peer expert backend")
        peer = plan._peer.for_tokens(self.max_tokens)
        capture = MoECapture(peer, any(w.lora for w in self.calls))
        peer.capture = capture
        borrowed = replace(plan, _peer=peer)
        rng = peer.rounding_rng
        stream = torch.cuda.Stream(device=rng.device)
        pool = torch.cuda.graph_pool_handle()
        cursor = rng.state_dict()
        stream.wait_stream(torch.cuda.current_stream(rng.device))
        try:
            with torch.cuda.stream(stream), torch.random.fork_rng(devices=[rng.device]):
                experts = peer.experts_per_rank * plan.group.size()
                layers = [_LayerBuffers(w, peer, capture, experts) for w in self.calls]
                sizes = [*range(_SPACING, self.max_tokens, _SPACING), self.max_tokens]
                for n in reversed(sizes):
                    capture.live_tokens.fill_(n)
                    with use_expert_batch(ExpertBatch(plan.group, n, (0,))):
                        self.buckets[n] = _capture_bucket(
                            borrowed, layers, n, pool, stream
                        )
            stream.synchronize()
        finally:
            rng.load_state_dict(cursor)
        self.live = capture.live_tokens

    @contextmanager
    def activate(self, tokens: int) -> Generator[None]:
        if self.tokens is not None:
            raise RuntimeError("Complete MoE backward before the next graphed forward")
        # Growing the model's workspace closes its old plan between batches.
        # Never launch kernels bound to the previous peer mappings.
        if self.plan is not None and not self.plan.uses_peer:
            self.close()
        if tokens > self.max_tokens:
            yield
            return
        self.done.wait()
        self.index = 0
        discovering = not self.buckets
        if not discovering:
            self.live.fill_(tokens)
        self.tokens = tokens
        try:
            yield
            if discovering:
                self._capture()
            elif self.index != len(self.calls):
                raise RuntimeError("MoE call count changed after capture")
        except BaseException:
            if discovering:
                self.close()
            raise
        finally:
            self.done.record()
            self.tokens = None

    def close(self) -> None:
        if self.buckets:
            self.done.synchronize()
        self.buckets.clear()
        self.calls.clear()
        self.plan = None
