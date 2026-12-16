"""Replay the shared MoE with fresh routes from each model's router.

The first training microbatch records expert operands in execution order.
Each call owns one set of buffers shared across sizes, including when the
same weights appear twice. Each size has its own forward/backward graph
pair per call. Only one microbatch at a time may use the pool.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Generator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..kernels.autograd import Function, FunctionCtx
from .adapter_routing import ExpertBatch, use_expert_batch
from .moe import MoEPlan, run_moe
from .moe_graph_weights import ExpertStaging, ExpertWeights

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..kernels.rounding_rng import SeedGenerator

_SPACING = 1024
# Variable ranks and exact source lengths can generate arbitrarily many
# layouts. Bound the graph count to one ordinary sweep at the default limit.
_MAX_DYNAMIC_BUCKETS = 16


def graph_capacity(tokens: int, limit: int) -> int:
    """The final bucket ends exactly at the per-rank workspace or user limit."""
    return min((tokens + _SPACING - 1) // _SPACING * _SPACING, limit)


def _stage(dest: Tensor, src: Tensor, capacity: int, fill: int = 0) -> None:
    n = src.size(0)
    dest[:n].copy_(src)
    if n < capacity:
        dest[n:capacity].fill_(fill)


class MoECapture:
    """Scratch shared by all layers. Only one backward uses it at a time."""

    def __init__(
        self,
        device: torch.device,
        tokens: int,
        hidden: int,
        topk: int,
        rank: int,
        recompute: bool,
    ) -> None:
        self.recompute = recompute
        self.tape_owner: torch.cuda.CUDAGraph | None = None
        self.live_tokens = torch.empty((), device=device, dtype=torch.long)
        self.max_tokens = torch.empty_like(self.live_tokens)
        self.dy = torch.ones(tokens, hidden, device=device, dtype=torch.bfloat16)
        self.topk = topk
        if rank:
            rows = tokens * topk
            self.dlow = self.dy.new_empty(tokens, 2 * rank)
            self.reduced = self.dlow.new_empty(rows, rank)
            self.dresidual = self.dlow.new_empty(rows, hidden)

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

    def lora_gradients(self, x: Tensor, rank: int, maximum: int) -> tuple[Tensor, ...]:
        # Padding the reduction dimension can change cuBLAS's split-K order.
        # Only these two weight gradients need the original dimensions.
        n = x.size(0)
        low = self.dlow[:n].view(n, 2, -1)[:, :, :rank]
        gate, up = (low.reshape(n, -1).T @ x).float().chunk(2)
        rows = maximum * self.topk
        down = self.dresidual[:rows].T @ self.reduced[:rows]
        return gate, up, down[:, :rank].float()


class _Factors:
    """Single-adapter factors alias their leaves. Variable banks use staging.

    The model stacks or narrows factors before entering run_moe. Backpropagate
    through those exact tensors so only active slots receive gradients.
    """

    def __init__(
        self,
        lora: tuple[Tensor, ...],
        variable: bool,
        exact: bool,
        gradients: tuple[Tensor, ...] | None = None,
    ) -> None:
        self.variable = variable
        self.mixed = bool(lora and lora[0].ndim == 3)
        self.deferred = bool(lora) and not self.mixed and not exact
        self.values = tuple(
            torch.zeros_like(p, memory_format=torch.contiguous_format)
            if variable
            else p.detach()
            for p in lora
        )
        # Single-adapter outer reductions run at the original row count.
        self.grads = (
            gradients
            if gradients is not None
            else tuple(
                torch.empty_like(p)
                for p in self.values
                if not self.deferred or p.ndim == 3
            )
        )

    def stage(self, params: tuple[Tensor, ...]) -> None:
        for dst, src in zip(self.values, params, strict=True):
            if self.variable:
                dst.copy_(src)
            elif not dst.is_set_to(src):
                raise RuntimeError("Fixed LoRA storage changed after capture")


class _LayerBuffers:
    """One set of activations per layer invocation across all graph sizes."""

    def __init__(
        self,
        weights: ExpertWeights,
        capture: MoECapture,
        experts: int,
        base_grads: tuple[Tensor, ...],
    ) -> None:
        self.weights = weights
        self.capture = capture
        device = capture.live_tokens.device
        self.base_grads = base_grads
        n, hidden = capture.dy.shape
        self.x = torch.randn(n, hidden, device=device, dtype=torch.bfloat16)
        self.ids = torch.randint(experts, (n, capture.topk), device=device)
        self.scores = torch.rand(n, capture.topk, device=device, dtype=torch.float32)
        self.y = torch.empty_like(self.x)
        self.dx = torch.empty_like(self.x)
        self.ds = torch.empty_like(self.scores)
        self.slots = torch.zeros(n, device=device, dtype=torch.long)

    def forward(
        self, plan: MoEPlan, n: int, factors: _Factors
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        x = self.x[:n].requires_grad_()
        scores = self.scores[:n].requires_grad_()
        w = self.weights.for_capture()
        params = tuple(
            p.detach().requires_grad_(not factors.deferred or p.ndim == 3)
            for p in factors.values
        )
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
            lora=params or None,
            adapter_slots=self.slots[:n] if factors.mixed else None,
        )
        inner = (p for p in params if p.requires_grad)
        return y, (x, scores, *inner, *w.parameters())


@dataclass(slots=True)
class _GraphPair:
    layer: _LayerBuffers
    capacity: int
    factors: _Factors
    forward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    backward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)

    def run(
        self,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
        *params: Tensor,
    ) -> None:
        layer, factors = self.layer, self.factors
        n = self.capacity
        _stage(layer.x, x, n)
        _stage(layer.ids, ids, n)
        _stage(layer.scores, scores, n)
        if slots is not None:
            _stage(layer.slots, slots, n, params[0].size(0) - 1)
        factors.stage(params[: len(factors.values)])
        self.forward.replay()


class _ReplayCtx(
    FunctionCtx[Tensor, Tensor, Tensor, Tensor | None, *tuple[Tensor, ...]]
):
    graphs: _GraphPair
    tokens: int
    maximum: int
    refresh: Callable[[], None] | None


class _Replay(Function):
    @staticmethod
    def forward(
        ctx: _ReplayCtx,
        graphs: _GraphPair,
        refresh: Callable[[], None] | None,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
        maximum: int,
        *params: Tensor,
    ) -> Tensor:
        ctx.refresh = refresh
        ctx.graphs = graphs
        ctx.tokens = x.size(0)
        ctx.maximum = maximum
        if graphs.layer.capture.recompute:
            ctx.save_for_backward(x, ids, scores, slots, *params)
        graphs.run(x, ids, scores, slots, *params)
        y = graphs.layer.y[: ctx.tokens]
        if graphs.layer.capture.recompute:
            graphs.layer.capture.tape_owner = graphs.forward
            return y.clone()
        return y

    @staticmethod
    def backward(ctx: _ReplayCtx, dy: Tensor) -> tuple[Tensor | None, ...]:
        graphs, n = ctx.graphs, ctx.tokens
        layer, factors = graphs.layer, graphs.factors
        # Unpacking can re-enter the checkpointed layer and restore its tape.
        # Another expert in the same checkpoint may have overwritten it since.
        saved = ctx.saved_tensors if layer.capture.recompute else None
        if ctx.refresh is not None:
            ctx.refresh()
        if saved is not None:
            if layer.capture.tape_owner is not graphs.forward:
                graphs.run(*saved)
            layer.capture.tape_owner = None
        _stage(layer.capture.dy, dy, graphs.capacity)
        graphs.backward.replay()
        # A variable bank shares gradient scratch across layers. AccumulateGrad
        # may also adopt the first incoming gradient as persistent storage.
        if not factors.deferred:
            dw = tuple(g.clone() for g in factors.grads)
        else:
            gate, up, down = layer.capture.lora_gradients(
                layer.x[:n], factors.values[0].size(0), ctx.maximum
            )
            gb, ub, da = (g.clone() for g in factors.grads)
            dw = gate, gb, up, ub, da, down
        dx, ds = layer.dx[:n], layer.ds[:n]
        if layer.capture.recompute:
            dx, ds = dx.clone(), ds.clone()
        base = (g.clone() for g in layer.base_grads)
        return None, None, dx, None, ds, None, None, *dw, *base


def _capture_bucket(
    plan: MoEPlan,
    layers: list[_LayerBuffers],
    factors: list[_Factors],
    n: int,
    pool: torch.cuda._POOL_HANDLE,
    stream: torch.cuda.Stream,
) -> list[_GraphPair]:
    """Capture in execution order, like make_graphed_callables.

    That helper retains independent outputs and gradients for every size.
    Copying into layer buffers here lets the pool recycle those allocations.
    """
    graphs = [_GraphPair(layer, n, f) for layer, f in zip(layers, factors, strict=True)]
    # torch.cuda.graph empties the allocator cache on entry. Warm all layers
    # together so their eager temporaries can reuse the same allocations.
    for pair in graphs:
        y, inputs = pair.layer.forward(plan, n, pair.factors)
        torch.autograd.grad(y, inputs, pair.layer.capture.dy[:n])
    del y, inputs

    if layers[0].capture.recompute:
        # Checkpointed layers share one tape, so capture each backward
        # immediately after its forward.
        for pair in graphs:
            _capture_group(plan, [pair], n, pool, stream)
    else:
        _capture_group(plan, graphs, n, pool, stream)
    return graphs


def _capture_group(
    plan: MoEPlan,
    graphs: list[_GraphPair],
    n: int,
    pool: torch.cuda._POOL_HANDLE,
    stream: torch.cuda.Stream,
) -> None:
    tape = []
    for pair in graphs:
        with torch.cuda.graph(pair.forward, pool=pool, stream=stream):
            y, inputs = pair.layer.forward(plan, n, pair.factors)
            pair.layer.y[:n].copy_(y.detach())
        tape.append((y, inputs))

    for pair in reversed(graphs):
        layer = pair.layer
        y, inputs = tape.pop()
        with torch.cuda.graph(pair.backward, pool=pool, stream=stream):
            grads = torch.autograd.grad(y, inputs, layer.capture.dy[:n])
            for dst, src in zip(
                (layer.dx[:n], layer.ds[:n], *pair.factors.grads, *layer.base_grads),
                grads,
                strict=True,
            ):
                dst.copy_(src)


@dataclass(frozen=True, slots=True)
class _Bucket:
    tokens: int
    source_lengths: tuple[int, ...]
    factor_shape: tuple[int, ...]


class MoEGraphs:
    """One workspace and graph pool for serial training microbatches."""

    def __init__(
        self,
        max_tokens: int,
        *,
        variable: bool = False,
        recompute: bool = False,
        exact: bool = False,
        sharded: bool = False,
        rng: SeedGenerator | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.exact = exact
        self.rng = rng
        self.recompute = recompute
        self.variable = variable or sharded
        self.sharded = sharded
        self.staging: ExpertStaging | None = None
        self.done = torch.cuda.Event()
        self.active = False
        self.index = 0
        self.plan: MoEPlan | None = None
        self.generation = 0
        self.replica_buffers: tuple[object, ...] = ()
        self.recomputing = False
        self.layers: list[_LayerBuffers] = []
        self.buckets: OrderedDict[_Bucket, list[_GraphPair]] = OrderedDict()
        self.capture: MoECapture | None = None
        self.pool: torch.cuda._POOL_HANDLE
        self.pending: list[tuple[ExpertWeights, _Factors]] = []

    def bind(self, batch: ExpertBatch) -> ExpertBatch:
        # Only the first training forward can own this microbatch's tape.
        if self.active and self.index == 0 and batch.max_tokens <= self.max_tokens:
            return replace(batch, replay=self)
        return batch

    def for_recompute(self, index: int) -> MoEGraphs | None:
        # Checkpoint recomputation revisits layers in reverse order. Discovery
        # ran eagerly and must also recompute eagerly, without recording twice.
        if self.pending:
            return None
        replay = copy(self)
        replay.index = index
        replay.recomputing = True
        return replay

    def _check_storage(self, plan: MoEPlan) -> None:
        # A wider adapter stack can grow the replica pool, even in an eager
        # scoring call. No graph may read the retired peer mappings.
        generation = plan._replicas.generation if plan._replicas is not None else 0
        if (
            self.plan is None
            or (plan.uses_peer and self.plan is not plan)
            or self.generation != generation
        ):
            self.close()
            self.generation = generation
            self.plan = plan

    def _factors(self, lora: tuple[Tensor, ...]) -> _Factors:
        # The variable bank is copied into each forward's tape. Fixed factors
        # alias their leaves. All layers and lengths can reuse gradient scratch.
        if self.pending and self.variable:
            return self.pending[0][1]
        for key, pairs in self.buckets.items():
            if key.factor_shape == self.key.factor_shape:
                return pairs[len(self.pending)].factors
        grads = self.pending[0][1].grads if self.pending else None
        return _Factors(lora, self.variable, self.exact, grads)

    def run(
        self,
        plan: MoEPlan,
        states: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
        batch: ExpertBatch,
        gate_up: ExpertBank,
        down: ExpertBank,
        gate_up_bias: Tensor | None,
        down_bias: Tensor | None,
        lora: tuple[Tensor, ...] | None,
    ) -> Tensor | None:
        tokens, maximum = states.size(0), batch.max_tokens
        weights = ExpertWeights(gate_up, down, gate_up_bias, down_bias)
        i = self.index
        if i == 0 and not self.recomputing:
            self._check_storage(plan)
            self.device, self.hidden, self.topk = (
                states.device,
                states.size(-1),
                ids.size(1),
            )
            self.experts = gate_up.shape[0] * (
                plan.group.size() if plan.group is not None else 1
            )
            self.limit = (
                min(plan._peer.tokens, self.max_tokens)
                if plan._peer is not None
                else self.max_tokens
            )
            self.maximum = maximum
            # All ranks make the same capture/eviction decision. Exact graphs
            # need the whole EP shape, including lengths on other ranks.
            self.key = _Bucket(
                tokens if self.exact else graph_capacity(maximum, self.limit),
                batch.source_lengths,
                tuple(lora[0].shape) if lora else (),
            )
            if self.key in self.buckets:
                self.buckets.move_to_end(self.key)
                assert self.capture is not None
                self.capture.live_tokens.fill_(tokens)
                self.capture.max_tokens.fill_(maximum)
        if self.plan is not plan and plan.group is not None:
            raise RuntimeError("MoE replay requires one peer workspace")
        self.index += 1
        # Whole-layer checkpointing can also rebuild packed scales per call.
        if self.staging is None and (
            self.sharded or getattr(gate_up, "reload", None) is not None
        ):
            self.staging = ExpertStaging(weights)
        if self.key not in self.buckets:
            if self.staging is not None:
                weights = self.staging.weights
            self.pending.append((weights, self._factors(lora or ())))
            return None
        graphs = self.buckets[self.key]
        if i >= len(graphs) or (
            self.staging is None and not graphs[i].layer.weights.matches(weights)
        ):
            raise RuntimeError(
                "Expert weights or call order changed after MoE graph capture"
            )
        refresh = self.staging.stage(weights) if self.staging is not None else None
        return _Replay.apply(
            graphs[i],
            refresh,
            states,
            ids,
            scores,
            slots,
            maximum,
            *(lora or ()),
            *weights.parameters(),
        )

    @torch.enable_grad()
    def _capture(self) -> None:
        plan = self.plan
        assert plan is not None
        staging = self.staging
        self._check_storage(plan)
        self.staging = staging
        peer = plan._peer
        rng = peer.rounding_rng if peer is not None else self.rng
        if self.capture is None:
            rank = (
                peer.rank
                if peer is not None
                and not self.exact
                and (self.variable or self.key.factor_shape)
                else 0
            )
            self.capture = MoECapture(
                self.device, self.limit, self.hidden, self.topk, rank, self.recompute
            )
            self.pool = torch.cuda.graph_pool_handle()
        capture = self.capture
        borrowed = plan
        if not self.exact:
            assert peer is not None
            view = peer.for_tokens(self.limit)
            view.capture = capture
            borrowed = replace(plan, _peer=view)
        stream = torch.cuda.Stream(device=self.device)
        cursor = rng.state_dict() if rng is not None else None
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with (
                torch.cuda.stream(stream),
                torch.random.fork_rng(devices=[self.device]),
            ):
                if not self.layers:
                    # One weight-gradient scratch per projection, copied out
                    # before a subsequent layer overwrites it.
                    base_grads = tuple(
                        torch.empty_like(p) for p in self.pending[0][0].parameters()
                    )
                    for w, _ in self.pending:
                        if self.recompute and self.layers:
                            layer = copy(self.layers[0])
                            layer.weights = w
                        else:
                            layer = _LayerBuffers(w, capture, self.experts, base_grads)
                        self.layers.append(layer)
                # A previous layout can have more slots or shorter spans.
                for layer in self.layers:
                    layer.slots.zero_()
                factors = [f for _, f in self.pending]
                # Do not pre-capture the Cartesian product of all possible
                # adapter counts, ranks and token sizes.
                if self.variable or self.exact:
                    sizes = [self.key.tokens]
                    if len(self.buckets) >= _MAX_DYNAMIC_BUCKETS:
                        self.done.synchronize()
                        self.buckets.popitem(last=False)
                else:
                    sizes = [*range(_SPACING, self.limit, _SPACING), self.limit]
                for n in reversed(sizes):
                    capture.live_tokens.fill_(n)
                    capture.max_tokens.fill_(n)
                    with use_expert_batch(
                        ExpertBatch(plan.group, self.maximum if self.exact else n, (0,))
                    ):
                        self.buckets[replace(self.key, tokens=n)] = _capture_bucket(
                            borrowed, self.layers, factors, n, self.pool, stream
                        )
            stream.synchronize()
            if plan._replicas is not None:
                # A second, eager forward can grow the pool before the captured
                # backward has used the original pointers.
                self.replica_buffers = plan._replicas.buffers()
        finally:
            if rng is not None and cursor is not None:
                rng.load_state_dict(cursor)

    @contextmanager
    def activate(self) -> Generator[None]:
        if self.active:
            raise RuntimeError("Complete MoE backward before the next graphed forward")
        self.done.wait()
        self.active = True
        self.index = 0
        try:
            yield
            if self.pending:
                self._capture()
            elif self.index and self.index != len(self.layers):
                raise RuntimeError("MoE call count changed after capture")
        except BaseException:
            if self.pending:
                self.close()
            raise
        finally:
            self.pending.clear()
            if self.capture is not None:
                self.capture.tape_owner = None
            self.done.record()
            self.active = False

    def close(self) -> None:
        if self.buckets:
            self.done.synchronize()
        self.buckets.clear()
        self.replica_buffers = ()
        self.layers.clear()
        self.capture = None
        self.staging = None
        self.plan = None
