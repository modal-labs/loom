"""CUDA graphs for the router and peer experts of a fixed GPT-OSS adapter."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.engine import _deterministic_training
from loom.hardware import training_gpu_family
from loom.kernels.autograd import Function, FunctionCtx
from loom.layers.adapter_routing import (
    ExpertBatch,
    ExpertGraphBuffers,
    use_expert_batch,
)
from loom.numerics import DType

if TYPE_CHECKING:
    from loom.layers.expert_lora import ExpertLoRA
    from loom.train import TrainingConfig

    from .model import GptOss

_SPACING = 1024
_MAX_TOKENS = 16384


def graph_capacity(tokens: int) -> int:
    """Round the per-rank workspace up only for sizes that use graphs."""
    if tokens > _MAX_TOKENS:
        return tokens
    return (tokens + _SPACING - 1) // _SPACING * _SPACING


def validate_graph_config(model: nn.Module, config: TrainingConfig) -> None:
    """Check eligibility before sharding parameters or allocating peer buffers."""
    from loom.train import ActivationCheckpointing

    from .model import GptOss

    if not isinstance(model, GptOss):
        raise ValueError("MoE CUDA graphs require GPT-OSS")
    adapter = model.lora_adapters[0] if len(model.lora_adapters) == 1 else None
    if adapter is None or not adapter.train_mlp or model.max_lora_rank is not None:
        raise ValueError("MoE CUDA graphs require one fixed expert LoRA")
    layout = config.parallelism
    if (
        config.ep_backend != "peer"
        or layout.ep < 2
        or layout.cp != layout.ep
        or layout.fsdp != 1
        or config.activation_checkpointing != ActivationCheckpointing.PREACT_MXFP8
        or config.expert_compute != DType.MXFP4
        or training_gpu_family(model.backbone.embed_tokens.weight.device) != "blackwell"
    ):
        raise ValueError(
            "MoE CUDA graphs require Blackwell, MXFP4 experts, preact_mxfp8, "
            "peer EP matching CP and no FSDP"
        )


def _stage(dest: Tensor, src: Tensor) -> None:
    n = src.size(1)
    dest[:, :n].copy_(src)
    if n < dest.size(1):
        dest[:, n:].zero_()


class _ReplayCtx(FunctionCtx):
    layer: _Layer
    tokens: int


class _Replay(Function):
    @staticmethod
    def forward(ctx: _ReplayCtx, layer: _Layer, x: Tensor, *params: Tensor) -> Tensor:
        ctx.layer = layer
        ctx.tokens = x.size(1)
        _stage(layer.x, x)
        layer.forward.replay()
        return layer.y[:, : ctx.tokens]

    @staticmethod
    def backward(
        ctx: _ReplayCtx, dy: Tensor
    ) -> tuple[None, Tensor, *tuple[Tensor, ...]]:
        layer = ctx.layer
        _stage(layer.dy, dy)
        layer.backward.replay()
        dx, *dw = layer.grads
        # AccumulateGrad can adopt the first incoming tensor as p.grad. Keep
        # those accumulators outside the storage overwritten by every replay.
        grads = tuple(
            g.clone() if p.grad is None else g
            for p, g in zip(layer.inner, dw, strict=True)
        )
        outer = layer.shared_gradients(ctx.tokens)
        return None, dx[:, : ctx.tokens], *grads, *outer


class _Layer:
    def __init__(
        self,
        lora: ExpertLoRA,
        x: Tensor,
        dy: Tensor,
        buffers: ExpertGraphBuffers,
        topk: int,
    ) -> None:
        self.inner = lora.gate_B, lora.up_B, lora.down_A
        self.params = (*self.inner, lora.gate_A, lora.up_A, lora.down_B)
        self.buffers = buffers
        self.rank = lora.rank
        self.topk = topk
        self.x = x.requires_grad_()
        self.dy = dy
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.y: Tensor
        self.grads: tuple[Tensor, ...]

    def grad(self, y: Tensor) -> tuple[Tensor, ...]:
        return torch.autograd.grad(y, (self.x, *self.inner), self.dy)

    def shared_gradients(self, n: int) -> tuple[Tensor, Tensor, Tensor]:
        # A longer K can change the cuBLAS split-K reduction even when all
        # extra rows are zero. Keep these two GEMMs at the eager dimensions.
        buf = self.buffers
        low = buf.gate_up_grad[:n].view(n, 2, -1)[:, :, : self.rank]
        gate, up = (low.reshape(n, -1).T @ self.x[0, :n]).float().chunk(2)
        rows = n * self.topk
        down = buf.down_grad[:rows].T @ buf.down_input[:rows]
        return gate, up, down[:, : self.rank].float()

    def __call__(self, hidden: Tensor) -> Tensor:
        x = hidden.view(1, -1, self.x.size(-1))
        return _Replay.apply(self, x, *self.params).view_as(hidden)


_active: ContextVar[dict[nn.Module, _Layer] | None] = ContextVar(
    "gpt_oss_moe_graphs", default=None
)


def current_graph(mlp: nn.Module) -> _Layer | None:
    layers = _active.get()
    # A custom loss may also call the model. Only replay the training forward.
    return layers.pop(mlp, None) if layers is not None else None


class MoEGraphs:
    """Capture sizes largest first, sharing the private pool and retained tensors.

    Replay one complete sequence (all forwards, then backwards in reverse)
    before switching sizes. No saved activation may cross that boundary.
    """

    def __init__(self, model: GptOss) -> None:
        self.buckets: dict[int, dict[nn.Module, _Layer]] = {}
        self.pending = False
        self.capture(model)

    @torch.enable_grad()
    def capture(self, model: GptOss) -> None:
        """Capture all buckets together, including after a full checkpoint restore."""
        if self.pending:
            raise RuntimeError("Cannot capture during a training microbatch")
        if self.buckets:
            self.close()
        ep = model.expert_parallel
        assert ep is not None and model.ep_backend == "peer"
        largest = min(model.peer_tokens_per_rank, _MAX_TOKENS)
        self.done = torch.cuda.Event()
        device = model.backbone.embed_tokens.weight.device
        self.live = torch.empty((), device=device, dtype=torch.long)
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        rng = model.rounding_rng
        cursor = rng.state_dict() if rng is not None else None
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with (
                torch.cuda.stream(stream),
                torch.random.fork_rng(devices=[device]),
                _deterministic_training(),
            ):
                peer = model.backbone.layers[0].mlp.experts.moe_plan._peer
                assert peer is not None and peer.replay_down and not peer.push_dy
                rows = largest * peer.topk
                buffers = ExpertGraphBuffers(
                    self.live,
                    torch.empty(
                        largest, 2 * peer.rank, device=device, dtype=torch.bfloat16
                    ),
                    torch.empty(rows, peer.rank, device=device, dtype=torch.bfloat16),
                    torch.empty(rows, peer.hidden, device=device, dtype=torch.bfloat16),
                )
                for n in range(largest, 0, -_SPACING):
                    self.live.fill_(n)
                    batch = ExpertBatch(ep.group, n, (0,), graph=buffers)
                    self.buckets[n] = self._capture(
                        model, batch, self.buckets.get(largest), pool, stream
                    )
            stream.synchronize()
            # Captured kernels retain raw pointers into the prepared weights.
            # Loading or moving a frozen bank invalidates its operand cache.
            self.operands = [
                (bank, getattr(bank, "_native_operands"))
                for bank in model.expert_banks()
            ]
        finally:
            if rng is not None and cursor is not None:
                rng.load_state_dict(cursor)

    def _capture(
        self,
        model: GptOss,
        batch: ExpertBatch,
        storage: dict[nn.Module, _Layer] | None,
        pool: torch.cuda._POOL_HANDLE,
        stream: torch.cuda.Stream,
    ) -> dict[nn.Module, _Layer]:
        assert batch.graph is not None
        n = batch.max_tokens
        layers: dict[nn.Module, _Layer] = {}
        for block in model.decoder_layers():
            mlp = block.mlp
            if storage is None:
                x = torch.randn(
                    1,
                    n,
                    mlp.experts.hidden_size,
                    device=self.live.device,
                    dtype=torch.bfloat16,
                )
                dy = torch.randn_like(x)
            else:
                x = storage[mlp].x.detach()[:, :n]
                dy = storage[mlp].dy[:, :n]
            layer = _Layer(
                mlp.experts.expert_lora,
                x,
                dy,
                batch.graph,
                model.backbone.config.num_experts_per_tok,
            )
            layers[mlp] = layer
            # Compile this shape and initialize native operand caches off-graph.
            with use_expert_batch(batch):
                layer.grad(mlp(layer.x)[0])

        for mlp, layer in layers.items():
            with (
                use_expert_batch(batch),
                torch.cuda.graph(layer.forward, pool=pool, stream=stream),
            ):
                layer.y = mlp(layer.x)[0]
                if storage is not None:
                    storage[mlp].y[:, :n].copy_(layer.y.detach())

        for mlp, layer in reversed(layers.items()):
            with torch.cuda.graph(layer.backward, pool=pool, stream=stream):
                layer.grads = layer.grad(layer.y)
                if storage is not None:
                    dx, *dw = storage[mlp].grads
                    shared = (dx[:, :n], *dw)
                    for dst, src in zip(shared, layer.grads, strict=True):
                        dst.copy_(src)
                    layer.grads = shared
            # Drop the capture's autograd history and release temporary outputs.
            layer.y = layer.y.detach() if storage is None else storage[mlp].y[:, :n]
        return layers

    @contextmanager
    def activate(self, tokens: int) -> Generator[None]:
        layers = self.buckets.get(graph_capacity(tokens))
        if layers is None:
            yield
            return
        if any(
            getattr(bank, "_native_operands", None) is not operands
            for bank, operands in self.operands
        ):
            raise RuntimeError("Expert weights changed after MoE graph capture")
        if self.pending:
            raise RuntimeError("Complete MoE backward before the next graphed forward")
        self.done.wait()
        self.live.fill_(tokens)
        self.pending = True
        token = _active.set(layers.copy())
        try:
            yield
        finally:
            _active.reset(token)
            self.done.record()
            self.pending = False

    def close(self) -> None:
        torch.cuda.synchronize(self.live.device)
        for layers in self.buckets.values():
            for layer in layers.values():
                layer.forward.reset()
                layer.backward.reset()
        self.buckets.clear()
        self.operands.clear()
