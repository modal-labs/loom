"""Replay peer experts with fresh routes from each model's eager router."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from ..hardware import training_gpu_family
from ..kernels.autograd import Function, FunctionCtx
from ..kernels.moe.torch_mlp import ReloadableWeight
from .adapter_routing import ExpertBatch, ExpertGraphBuffers, use_expert_batch
from .moe import MoEPlan, run_moe

if TYPE_CHECKING:
    from ..kernels.moe.cute_mlp import ExpertBank
    from ..train import TrainingConfig

_SPACING = 1024
_MAX_TOKENS = 16384


def graph_capacity(tokens: int) -> int:
    """Round the per-rank workspace up only for sizes that use graphs."""
    if tokens > _MAX_TOKENS:
        return tokens
    return (tokens + _SPACING - 1) // _SPACING * _SPACING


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


class _ReplayCtx(FunctionCtx):
    layer: _Layer
    tokens: int


class _Replay(Function):
    @staticmethod
    def forward(
        ctx: _ReplayCtx,
        layer: _Layer,
        x: Tensor,
        ids: Tensor,
        scores: Tensor,
        *params: Tensor,
    ) -> Tensor:
        ctx.layer = layer
        ctx.tokens = x.size(0)
        _stage(layer.x, x)
        _stage(layer.ids, ids)
        _stage(layer.scores, scores)
        layer.forward.replay()
        return layer.y[: ctx.tokens]

    @staticmethod
    def backward(
        ctx: _ReplayCtx, dy: Tensor
    ) -> tuple[None, Tensor, None, Tensor, *tuple[Tensor, ...]]:
        layer = ctx.layer
        _stage(layer.dy, dy)
        layer.backward.replay()
        dx, ds, *dw = layer.grads
        # AccumulateGrad can adopt the first incoming tensor as p.grad. Keep
        # those accumulators outside the storage overwritten by every replay.
        grads = tuple(
            g.clone() if p.grad is None else g
            for p, g in zip(layer.inner, dw, strict=True)
        )
        n = ctx.tokens
        return None, dx[:n], None, ds[:n], *grads, *layer.shared_gradients(n)


class _Layer:
    def __init__(
        self,
        experts: _Experts,
        tokens: int,
        buffers: ExpertGraphBuffers,
        storage: _Layer | None,
    ) -> None:
        self.inner: tuple[Tensor, ...] = ()
        self.outer: tuple[Tensor, ...] = ()
        if experts.lora is not None:
            ga, gb, ua, ub, da, db = experts.lora
            self.inner = gb, ub, da
            self.outer = ga, ua, db
        # The discovery pass can still own autograd nodes on the default
        # stream. Fresh leaves isolate capture while aliasing optimizer storage.
        self.factors = (
            tuple(p.detach().requires_grad_() for p in experts.lora)
            if experts.lora is not None
            else None
        )
        self.buffers = buffers
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.y: Tensor
        self.grads: tuple[Tensor, ...]
        if storage is None:
            device = buffers.live_tokens.device
            self.x = torch.randn(
                tokens, experts.down.shape[1], device=device, dtype=torch.bfloat16
            )
            self.dy = torch.randn_like(self.x)
        else:
            self.x = storage.x.detach()[:tokens]
            self.dy = storage.dy[:tokens]
        self.x.requires_grad_()

    def prepare_routes(
        self, topk: int, total_experts: int, storage: _Layer | None
    ) -> None:
        n = self.x.size(0)
        if storage is None:
            self.ids = torch.randint(total_experts, (n, topk), device=self.x.device)
            self.scores = torch.rand(n, topk, device=self.x.device, dtype=torch.float32)
        else:
            self.ids = storage.ids[:n]
            self.scores = storage.scores.detach()[:n]
        self.scores.requires_grad_()

    def apply(self, plan: MoEPlan, weights: _Experts) -> Tensor:
        # Establish the input's autograd edge on the capture stream before
        # the source LoRA projection forks to its own stream.
        return run_moe(
            plan,
            self.x.view_as(self.x),
            self.ids,
            self.scores,
            weights.gate_up,
            weights.down,
            gate_up_bias=weights.gate_up_bias,
            down_bias=weights.down_bias,
            lora=self.factors,
        )

    def grad(self, y: Tensor) -> tuple[Tensor, ...]:
        f = self.factors
        inner = (f[1], f[3], f[4]) if f is not None else ()
        return torch.autograd.grad(y, (self.x, self.scores, *inner), self.dy)

    def shared_gradients(self, n: int) -> tuple[Tensor, ...]:
        # A longer K can change the cuBLAS split-K reduction even when all
        # extra rows are zero. Keep these two GEMMs at the eager dimensions.
        if not self.outer:
            return ()
        rank = self.outer[0].size(0)
        buf = self.buffers
        low = buf.gate_up_grad[:n].view(n, 2, -1)[:, :, :rank]
        gate, up = (low.reshape(n, -1).T @ self.x[:n]).float().chunk(2)
        rows = n * self.ids.size(1)
        down = buf.down_grad[:rows].T @ buf.down_input[:rows]
        return gate, up, down[:, :rank].float()


class MoEGraphs:
    """Learn the order of run_moe calls on the first eligible training pass.

    Capture sizes largest first, sharing the pool and retained tensors. Each
    occurrence gets a separate activation even when a decoder reuses weights.
    Replay all forwards, then backwards in reverse before switching sizes.
    """

    def __init__(self) -> None:
        self.buckets: dict[int, list[_Layer]] = {}
        self.calls: list[_Experts] = []
        self.plan: MoEPlan | None = None
        self.pending = False
        self.index = 0
        self.done = torch.cuda.Event()
        self.live: Tensor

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
        layer = self.buckets[graph_capacity(self.tokens)][i]
        return _Replay.apply(layer, x, ids, scores, *layer.inner, *layer.outer)

    @torch.enable_grad()
    def capture(self) -> None:
        plan = self.plan
        if plan is None or plan._peer is None or plan.group is None:
            raise ValueError("MoE CUDA graphs require the shared peer expert backend")
        peer = plan._peer
        largest = min(peer.tokens, _MAX_TOKENS)
        rng = peer.rounding_rng
        device = rng.device
        self.live = torch.empty((), device=device, dtype=torch.long)
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        buckets = {}
        cursor = rng.state_dict()
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with torch.cuda.stream(stream), torch.random.fork_rng(devices=[device]):
                rows = (
                    largest * peer.topk if any(call.lora for call in self.calls) else 0
                )
                buffers = ExpertGraphBuffers(
                    self.live,
                    torch.empty(
                        largest, 2 * peer.rank, device=device, dtype=torch.bfloat16
                    ),
                    torch.empty(rows, peer.rank, device=device, dtype=torch.bfloat16),
                    torch.empty(rows, peer.hidden, device=device, dtype=torch.bfloat16),
                )
                storage = None
                for n in range(largest, 0, -_SPACING):
                    self.live.fill_(n)
                    batch = ExpertBatch(plan.group, n, (0,), capture=buffers)
                    with use_expert_batch(batch):
                        layers = self._capture(plan, n, buffers, storage, pool, stream)
                    buckets[n] = layers
                    if storage is None:
                        storage = layers
                self.live.fill_(self.tokens)
            stream.synchronize()
        finally:
            rng.load_state_dict(cursor)
        self.buckets = buckets

    def _capture(
        self,
        plan: MoEPlan,
        n: int,
        buffers: ExpertGraphBuffers,
        storage: list[_Layer] | None,
        pool: torch.cuda._POOL_HANDLE,
        stream: torch.cuda.Stream,
    ) -> list[_Layer]:
        peer = plan._peer
        assert peer is not None and plan.group is not None
        layers: list[_Layer] = []
        for i, weights in enumerate(self.calls):
            base = storage[i] if storage is not None else None
            layer = _Layer(weights, n, buffers, base)
            layer.prepare_routes(
                peer.topk, peer.experts_per_rank * plan.group.size(), base
            )
            layers.append(layer)
            # Compile the shape and grow any peer scratch before capture.
            layer.grad(layer.apply(plan, weights))

        for i, layer in enumerate(layers):
            with torch.cuda.graph(layer.forward, pool=pool, stream=stream):
                layer.y = layer.apply(plan, self.calls[i])
                if storage is not None:
                    storage[i].y[:n].copy_(layer.y.detach())

        for i in reversed(range(len(layers))):
            layer = layers[i]
            with torch.cuda.graph(layer.backward, pool=pool, stream=stream):
                layer.grads = layer.grad(layer.y)
                if storage is not None:
                    dx, ds, *dw = storage[i].grads
                    shared = (dx[:n], ds[:n], *dw)
                    for dst, src in zip(shared, layer.grads, strict=True):
                        dst.copy_(src)
                    layer.grads = shared
            layer.factors = None
            layer.y = layer.y.detach() if storage is None else storage[i].y[:n]
        return layers

    @contextmanager
    def activate(self, tokens: int) -> Generator[None]:
        if tokens > _MAX_TOKENS:
            yield
            return
        if self.pending:
            raise RuntimeError("Complete MoE backward before the next graphed forward")
        self.done.wait()
        self.tokens = tokens
        self.index = 0
        if self.buckets:
            self.live.fill_(tokens)
        self.pending = True
        try:
            yield
            if not self.buckets:
                self.capture()
            elif self.index != len(self.calls):
                raise RuntimeError("MoE call count changed after capture")
        except BaseException:
            if not self.buckets:
                self.calls.clear()
                self.plan = None
            raise
        finally:
            self.done.record()
            self.pending = False

    def close(self) -> None:
        if self.buckets:
            torch.cuda.synchronize(self.live.device)
        for layers in self.buckets.values():
            for layer in layers:
                layer.forward.reset()
                layer.backward.reset()
        self.buckets.clear()
        self.calls.clear()
        self.plan = None
