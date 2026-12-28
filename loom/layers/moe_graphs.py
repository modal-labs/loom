"""Replay the shared MoE with fresh routes from each model's router.

An eager dummy pass at startup warms the experts and records their operands.
Each call has a graph pair per size, even when weights are reused. All
pairs share one layer's buffers. Only one microbatch at a time may use the pool.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..kernels.autograd import Function, FunctionCtx
from ..kernels.moe.capture import MoECapture, use_capture
from .adapter_routing import ExpertBatch, use_expert_batch
from .moe import MoEPlan, run_moe
from .moe_graph_weights import ExpertStaging, ExpertWeights

if TYPE_CHECKING:
    from ..numerics import DType
    from .moe import _ExpertParams
    from .moe_config import MoEGradKeys

_SPACING = 1024


def graph_capacity(tokens: int, limit: int) -> int:
    """The final bucket ends exactly at the per-rank workspace or user limit."""
    return min((tokens + _SPACING - 1) // _SPACING * _SPACING, limit)


def _stage(dest: Tensor, src: Tensor, capacity: int, fill: int = 0) -> None:
    n = src.size(0)
    dest[:n].copy_(src)
    if n < capacity:
        dest[n:capacity].fill_(fill)


class _Factors:
    """Single-adapter factors alias their leaves. Variable banks use staging.

    The model stacks or narrows factors before entering run_moe. Backpropagate
    through those exact tensors so only active slots receive gradients.
    """

    def __init__(
        self,
        lora: tuple[Tensor, ...],
        variable: bool,
        gradients: tuple[Tensor, ...] | None = None,
    ) -> None:
        self.variable = variable
        self.mixed = bool(lora) and lora[0].ndim == 3
        self.deferred = bool(lora) and not self.mixed
        self.values = tuple(
            # A BF16 .to() must not alias shared staging on the backward tape.
            torch.empty_like(
                p, dtype=torch.float32, memory_format=torch.contiguous_format
            )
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
    """Layer operands and staging buffers shared across graph sizes."""

    def __init__(
        self,
        weights: ExpertWeights,
        factors: _Factors,
        capture: MoECapture,
        base_grads: tuple[Tensor, ...],
    ) -> None:
        self.weights = weights
        self.factors = factors
        self.capture = capture
        device = capture.live_rows.device
        self.base_grads = base_grads
        # Capture records addresses. Replay stages every input, including padding.
        n = capture.dy.size(0)
        self.x = torch.empty_like(capture.dy)
        self.ids = torch.empty(n, capture.topk, device=device, dtype=torch.long)
        self.scores = torch.empty_like(self.ids, dtype=torch.float32)
        self.y = torch.empty_like(self.x)
        self.dx = torch.empty_like(self.x)
        self.ds = torch.empty_like(self.scores)
        self.slots = self.ids.new_empty(n)

    def forward(self, plan: MoEPlan, n: int) -> tuple[Tensor, tuple[Tensor, ...]]:
        x = self.x[:n].requires_grad_()
        scores = self.scores[:n].requires_grad_()
        w = self.weights.for_capture()
        factors = self.factors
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
            grad_keys=w.grad_keys,
            gate_up_bias=w.gate_up_bias,
            down_bias=w.down_bias,
            output_norm=w.output_norm,
            lora=params or None,
            adapter_slots=self.slots[:n] if factors.mixed else None,
        )
        inner = (p for p in params if p.requires_grad)
        return y, (x, scores, *inner, *w.parameters())


def _live_blocks(pool: torch.cuda._POOL_HANDLE, device: torch.device) -> dict[int, int]:
    # Capture only. Some kernels hold backward inputs in closures, where
    # saved_tensors_hooks would miss them. Count each backing allocation once.
    return {
        block["address"]: block["requested_size"]
        for segment in torch.cuda.memory_snapshot(pool, include_traces=False)
        if segment["device"] == device.index
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    }


def _borrow(address: int, size: int, device: torch.device) -> Tensor:
    # The graphs own the pool for the lifetime of the pair. Keeping the
    # original tensors alive would prevent recycling their blocks at capture.
    storage = torch._C._construct_storage_from_data_pointer(address, device, size)
    # Copy whole words when possible. This widens the foreach loads and
    # stores without converting the underlying activations.
    dtype = torch.int32 if size % 4 == 0 else torch.uint8
    return torch.empty(0, dtype=dtype, device=device).set_(storage)


@dataclass(slots=True)
class _GraphPair:
    layer: _LayerBuffers
    capacity: int
    forward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    backward: torch.cuda.CUDAGraph = field(default_factory=torch.cuda.CUDAGraph)
    tape: tuple[Tensor, ...] = ()

    def stage(
        self,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
    ) -> None:
        layer = self.layer
        n = self.capacity
        _stage(layer.x, x, n)
        # Stable local sorting must leave every live route in its original
        # position, including for stochastic rounding of expert gradients.
        _stage(layer.ids, ids, n, layer.weights.gate_up.shape[0] - 1)
        _stage(layer.scores, scores, n)
        if slots is not None:
            _stage(layer.slots, slots, n, layer.factors.values[0].size(0) - 1)

    def replay_forward(
        self,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
        lora: tuple[Tensor, ...],
    ) -> Tensor:
        self.stage(x, ids, scores, slots)
        self.layer.factors.stage(lora)
        self.forward.replay()
        return self.layer.y[: x.size(0)].clone()

    def capture(
        self, plan: MoEPlan, pool: torch.cuda._POOL_HANDLE, stream: torch.cuda.Stream
    ) -> None:
        # Capture F1, B1, F2, B2, ... so all layers can reuse the same blocks.
        layer, n = self.layer, self.capacity
        device = layer.x.device
        recompute = layer.capture.recompute
        before = {} if recompute else _live_blocks(pool, device)
        with torch.cuda.graph(self.forward, pool=pool, stream=stream):
            y, inputs = layer.forward(plan, n)
            layer.y[:n].copy_(y.detach())
        # Release the output unless backward itself retains its storage.
        edge = torch.autograd.graph.get_gradient_edge(y)
        del y
        if not recompute:
            live = _live_blocks(pool, device)
            self.tape = tuple(
                _borrow(addr, size, device)
                for addr, size in live.items()
                if addr not in before
            )
            if not self.tape:
                raise RuntimeError("Missing MoE activations in the CUDA graph pool")
        with torch.cuda.graph(self.backward, pool=pool, stream=stream):
            grads = torch.autograd.grad(edge, inputs, layer.capture.dy[:n])
            for dst, src in zip(
                (layer.dx[:n], layer.ds[:n], *layer.factors.grads, *layer.base_grads),
                grads,
                strict=True,
            ):
                dst.copy_(src)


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
        layer = graphs.layer
        lora = params[: len(layer.factors.values)]
        output = graphs.replay_forward(x, ids, scores, slots, lora)
        if layer.capture.recompute:
            layer.capture.tape_owner = graphs.forward
            saved = lora
        else:
            # These copies live in the ordinary allocator only until backward.
            saved = tuple(torch.empty_like(t) for t in graphs.tape)
            torch._foreach_copy_(saved, graphs.tape)
        ctx.save_for_backward(x, ids, scores, slots, *saved)
        return output

    @staticmethod
    def backward(ctx: _ReplayCtx, dy: Tensor) -> tuple[Tensor | None, ...]:
        graphs, n = ctx.graphs, ctx.tokens
        layer, factors = graphs.layer, graphs.layer.factors
        # Unpacking a whole-layer checkpoint can itself restore this tape.
        x, ids, scores, slots, *saved = ctx.saved_tensors
        if ctx.refresh is not None:
            ctx.refresh()
        if layer.capture.tape_owner is not graphs.forward:
            graphs.stage(x, ids, scores, slots)
            if layer.capture.recompute:
                factors.stage(tuple(saved))
                graphs.forward.replay()
            else:
                torch._foreach_copy_(graphs.tape, saved)
        layer.capture.tape_owner = None
        _stage(layer.capture.dy, dy, graphs.capacity)
        graphs.backward.replay()
        # A variable bank shares gradient scratch across layers. AccumulateGrad
        # may also adopt the first incoming gradient as persistent storage.
        if not factors.deferred:
            dw = tuple(g.clone() for g in factors.grads)
        else:
            *source, down = layer.capture.lora_gradients(
                layer.x[:n], factors.values[0].size(0), ctx.maximum
            )
            *inner, da = (g.clone() for g in factors.grads)
            pairs = zip(source, inner, strict=True)
            dw = (*(g for pair in pairs for g in pair), da, down)
        dx, ds = layer.dx[:n].clone(), layer.ds[:n].clone()
        base = (g.clone() for g in layer.base_grads)
        return None, None, dx, None, ds, None, None, *dw, *base


class MoEGraphs:
    """One workspace and graph pool for serial scoring and training microbatches."""

    def __init__(
        self,
        max_tokens: int,
        *,
        variable: bool = False,
        recompute: bool = False,
        sharded: bool = False,
    ) -> None:
        self.max_tokens = max_tokens
        self.recompute = recompute
        self.variable = variable or sharded
        self.sharded = sharded
        self.staging: ExpertStaging | None = None
        self.done = torch.cuda.Event()
        self.active = False
        self.index = 0
        self.plan: MoEPlan | None = None
        self.operand_formats: tuple[DType | None, DType | None] = (None, None)
        self.generation = 0
        self.replica_buffers: tuple[object, ...] = ()
        self.recomputing = False
        self.layers: list[_LayerBuffers] = []
        self.buckets: dict[int, list[_GraphPair]] = {}
        self.capture: MoECapture | None = None
        self.pending: list[tuple[ExpertWeights, _Factors]] = []

    def bind(self, batch: ExpertBatch) -> ExpertBatch:
        # A nested forward must not overwrite the active graph pool.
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
        # No graph may read retired peer mappings after a workspace resize.
        generation = plan._replicas.generation if plan._replicas is not None else 0
        if (
            self.plan is None
            or self.operand_formats != plan.operand_formats
            or (plan.uses_peer and self.plan is not plan)
            or self.generation != generation
        ):
            self.close()
            self.generation = generation
            self.plan = plan
            self.operand_formats = plan.operand_formats

    def _factors(self, lora: tuple[Tensor, ...]) -> _Factors:
        # The variable bank is copied into each forward's tape. Fixed factors
        # alias their leaves. All layers and lengths can reuse gradient scratch.
        if self.pending and self.variable:
            return self.pending[0][1]
        grads = self.pending[0][1].grads if self.pending else None
        return _Factors(lora, self.variable, grads)

    def run(
        self,
        plan: MoEPlan,
        states: Tensor,
        ids: Tensor,
        scores: Tensor,
        slots: Tensor | None,
        batch: ExpertBatch,
        params: _ExpertParams,
        grad_keys: MoEGradKeys,
    ) -> Tensor | None:
        tokens, maximum = states.size(0), batch.max_tokens
        gate_up, down, gate_up_bias, down_bias, lora, output_norm = params
        weights = ExpertWeights(
            gate_up, down, gate_up_bias, down_bias, output_norm, grad_keys
        )
        i = self.index
        if i == 0 and not self.recomputing:
            self._check_storage(plan)
            if not self.buckets and not torch.is_grad_enabled():
                # Resizing the peer workspace can invalidate warmed graphs.
                return None
            self.device, self.hidden, self.topk = (
                states.device,
                states.size(-1),
                ids.size(1),
            )
            self.limit = (
                min(plan._peer.tokens, self.max_tokens)
                if plan._peer is not None
                else self.max_tokens
            )
            self.key = graph_capacity(maximum, self.limit)
            if self.key in self.buckets:
                assert self.capture is not None
                self.capture.live_rows.fill_(tokens * self.topk)
                self.capture.max_rows.fill_(maximum * self.topk)
        if self.plan is not plan and plan.group is not None:
            raise RuntimeError("MoE replay requires one peer workspace")
        if self.operand_formats != plan.operand_formats:
            raise RuntimeError("MoE replay requires consistent operand formats")
        self.index += 1
        # Whole-layer checkpointing can also rebuild packed scales per call.
        if self.staging is None and (
            self.sharded or getattr(gate_up, "reload", None) is not None
        ):
            self.staging = ExpertStaging(weights)
        if self.staging and self.staging.weights.norm_eps != weights.norm_eps:
            raise RuntimeError("Staged experts must share one output norm epsilon")
        if self.key not in self.buckets:
            if self.staging is not None:
                weights = self.staging.for_layer(weights)
            self.pending.append((weights, self._factors(lora or ())))
            return None
        graphs = self.buckets[self.key]
        if i >= len(graphs) or not graphs[i].layer.weights.matches(
            weights, staged=self.staging is not None
        ):
            raise RuntimeError(
                "Expert weights or call order changed after MoE graph capture"
            )
        refresh = self.staging.stage(weights) if self.staging is not None else None
        if not torch.is_grad_enabled():
            # The next replay can overwrite the activations in the graph pool.
            return graphs[i].replay_forward(states, ids, scores, slots, lora or ())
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
        factors = self.pending[0][1]
        rank = factors.values[0].size(0) if factors.deferred else 0
        down_rank = rank
        if rank and plan.backend == "cute":
            down_rank = peer.rank if peer is not None else (rank + 7) // 8 * 8
        capture = self.capture = MoECapture(
            self.device,
            self.limit,
            self.hidden,
            self.topk,
            rank,
            down_rank,
            plan.activation.gated,
            self.recompute,
        )
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), use_capture(capture):
            # One weight-gradient scratch per projection, copied out
            # before a subsequent layer overwrites it.
            base_grads = tuple(
                torch.empty(
                    p.shape, device=p.device, dtype=p.grad_dtype or torch.float32
                )
                if p.grad_dtype != p.dtype
                else torch.empty_like(p)
                for p in self.pending[0][0].for_capture().parameters()
            )
            for w, factors in self.pending:
                if self.layers:
                    layer = copy(self.layers[0])
                    layer.weights = w
                    layer.factors = factors
                else:
                    layer = _LayerBuffers(w, factors, capture, base_grads)
                self.layers.append(layer)
            # Capture largest first so smaller sizes can reuse the same pool.
            sizes = [*range(_SPACING, self.limit, _SPACING), self.limit]
            for n in reversed(sizes):
                with use_expert_batch(ExpertBatch(plan.group, n, (0,))):
                    graphs = [_GraphPair(layer, n) for layer in self.layers]
                    for pair in graphs:
                        pair.capture(plan, pool, stream)
                    self.buckets[n] = graphs
        stream.synchronize()
        if plan._replicas is not None:
            # A second, eager forward can grow the pool before the captured
            # backward has used the original pointers.
            self.replica_buffers = plan._replicas.buffers()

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
