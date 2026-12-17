"""Inkling 2 text decoder with attention residuals and optional recurrent layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loom.kernels.recurrent_gate import FrozenRecurrentGate
from loom.layers.context import SegmentedShard, contiguous_context

from ..base import run_layer
from .attention import Attention, ShortConv
from .moe import MoE

if TYPE_CHECKING:
    from loom.layers.linear import LoRALinear
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import ActivationCheckpointing

    from .checkpoint import Inkling2Config


def _normalize(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    # Residual reads and controller gates are FP32. Round after the gain.
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps).to(weight.dtype)


_compiled_norm = torch.compile(_normalize, dynamic=True, fullgraph=True)


class _Norm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        normalize = _compiled_norm if x.is_cuda else _normalize
        return normalize(x, self.weight, self.eps)


class _ResidualQueries(nn.Module):
    def __init__(self, config: Inkling2Config) -> None:
        super().__init__()
        width = config.hidden_size

        def query(shape: tuple[int, ...]) -> nn.Parameter:
            return nn.Parameter(torch.zeros(shape, dtype=torch.float32))

        # Layer zero consumes the embedding directly and has no attention query.
        self.attn_queries = nn.ParameterList(
            query((width,) if i in config.local_layer_ids else (3, width))
            for i in range(1, config.num_hidden_layers)
        )
        self.mlp_queries = nn.ParameterList(
            query((width,)) for _ in range(config.num_hidden_layers)
        )
        self.output_query = query((width,))


def _read(blocks: tuple[Tensor, ...], query: Tensor) -> tuple[Tensor, ...]:
    """Each token independently attends over normalized block sums."""
    if query.is_cuda and not query.requires_grad:
        from loom.kernels.attention.residual import residual_attention

        return residual_attention(blocks, query)
    width = query.size(-1)
    states = torch.stack(blocks, dim=-2).float()
    values = F.rms_norm(states, (width,), eps=1e-6)
    scores = F.linear(values, query.view(-1, width).float() * (width**-0.5))
    return (scores.mT.softmax(-1) @ values).unbind(-2)


def _controller(
    x: Tensor,
    message: Tensor,
    down: Tensor,
    gain: Tensor,
    forget: Tensor,
    norm: Tensor,
    eps: float,
) -> Tensor:
    def features(t: Tensor) -> Tensor:
        return F.rms_norm(t.float(), (t.size(-1),), eps=eps).to(down.dtype)

    pair = torch.cat((features(x), features(message)), dim=-1)
    latent = F.linear(pair, down).flatten(0, -2)
    weights = torch.cat((gain, forget))
    gates = F.linear(latent.float(), weights.float())
    add, remove = gates.view(*x.shape[:-1], -1).tanh().chunk(2, dim=-1)
    return _normalize(x * (1 - remove) + message * add, norm, eps)


_compiled_controller = torch.compile(_controller, dynamic=True, fullgraph=True)


class _Controller(nn.Module):
    """Gate one message from the preceding pass into a sublayer input."""

    def __init__(self, width: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * width))
        self.gain_weight = nn.Parameter(torch.empty(width, rank))
        self.forget_weight = nn.Parameter(torch.empty(width, rank))
        for weight in self.parameters():
            nn.init.normal_(weight, std=weight.size(1) ** -0.5)

    def forward(self, x: Tensor, message: Tensor, norm: _Norm) -> Tensor:
        weights = self.down_weight, self.gain_weight, self.forget_weight, norm.weight
        if (
            x.is_cuda
            and x.dtype == message.dtype == torch.float32
            and all(w.dtype == torch.bfloat16 and not w.requires_grad for w in weights)
        ):
            with torch.cuda.device(x.device):
                return FrozenRecurrentGate.apply(
                    x.contiguous(),
                    message.contiguous(),
                    self.down_weight,
                    torch.cat((self.gain_weight, self.forget_weight)),
                    norm.weight.contiguous(),
                    self.eps,
                )
        controller = _compiled_controller if x.is_cuda else _controller
        return controller(x, message, *weights, self.eps)


@dataclass(frozen=True)
class _Sequence:
    positions: Tensor
    context_parallel: ContextShard | None
    documents: tuple[int, ...] | None


class _Layer(nn.Module):
    # Completed blocks pass through unchanged. The newly written residual is last.
    residual_output_index = -1

    def __init__(
        self,
        config: Inkling2Config,
        index: int,
        expert_range: tuple[int, int] | None,
    ) -> None:
        super().__init__()
        width, eps = config.hidden_size, config.rms_norm_eps
        self.local = index in config.local_layer_ids
        self.starts_block = index % config.n_layers_per_attn_res_block == 0
        if self.local:
            self.attn_norm = _Norm(width, eps)
        else:
            self.q_input_norm = _Norm(width, eps)
            self.k_input_norm = _Norm(width, eps)
            self.v_input_norm = _Norm(width, eps)
        self.mlp_norm = _Norm(width, eps)
        self.attn = Attention(config, local=self.local)
        self.attn_sconv = ShortConv(width, config.sconv_kernel_size)
        self.mlp = MoE(config, index, expert_range=expert_range)
        self.mlp_sconv = ShortConv(width, config.sconv_kernel_size)
        loop = config.loop_config
        if loop is not None and loop.core_start <= index < loop.core_end:
            self.controllers = nn.ModuleDict(
                {
                    name: _Controller(width, loop.gate_rank, eps)
                    for name in ("attn", "k", "v", "mlp")
                }
            )

    def forward(
        self,
        partial: Tensor,
        completed: tuple[Tensor, ...],
        sequence: _Sequence,
        attn_query: Tensor | None,
        mlp_query: Tensor,
        previous: tuple[Tensor, ...],
        message_queries: Tensor | None,
        layer_index: int,
    ) -> tuple[Tensor, ...]:
        positions, context_parallel = sequence.positions, sequence.context_parallel
        inputs = (
            (partial,)
            if attn_query is None
            else _read((*completed, partial), attn_query)
        )
        q, k, v = inputs * 3 if len(inputs) == 1 else inputs
        if message_queries is not None:
            mq, mk, mv, mlp_message = _read(previous, message_queries)
            q = self.controllers["attn"](
                q, mq, self.attn_norm if self.local else self.q_input_norm
            )
            k = self.controllers["k"](
                k, mk, self.attn_norm if self.local else self.k_input_norm
            )
            v = self.controllers["v"](
                v, mv, self.attn_norm if self.local else self.v_input_norm
            )
        elif self.local:
            q = k = v = self.attn_norm(q)
        else:
            q = self.q_input_norm(q)
            k = self.k_input_norm(k)
            v = self.v_input_norm(v)
        attention = self.attn_sconv(
            self.attn(q, k, v, positions, context_parallel, sequence.documents),
            positions,
            context_parallel,
        )

        # The block boundary falls between the attention read and its write.
        updated = attention.float()
        if self.starts_block:
            completed = (*completed, partial)
        else:
            updated = updated + partial.float()
        (x,) = _read((*completed, updated), mlp_query)
        if message_queries is not None:
            x = self.controllers["mlp"](x, mlp_message, self.mlp_norm)
        else:
            x = self.mlp_norm(x)
        mlp = self.mlp_sconv(
            self.mlp(x, layer_index=layer_index), positions, context_parallel
        )
        return (*completed, (updated + mlp).to(partial.dtype))


class Decoder(nn.Module):
    """The checkpoint's model.llm stack up to and including the final norm."""

    unembed: nn.Linear | LoRALinear
    checkpointing: ActivationCheckpointing | None = None

    def __init__(
        self, config: Inkling2Config, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        if not config.attn_res_normalize_values:
            raise ValueError("Inkling 2 requires normalized attention residual values")
        self.config = config
        width = config.hidden_size
        self.embed = nn.Embedding(config.vocab_size, width)
        self.embed_norm = _Norm(width, config.rms_norm_eps)
        self.layers = nn.ModuleList(
            _Layer(config, index, expert_range)
            for index in range(config.num_hidden_layers)
        )
        self.attn_res = _ResidualQueries(config)
        self.norm = _Norm(width, config.rms_norm_eps)
        if (loop := config.loop_config) is not None:
            shape = (2 * (loop.core_end - loop.core_start), width)
            self.middle_cycle_cross_pass_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )
            self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )

    def _layers(
        self,
        indices: range,
        blocks: tuple[Tensor, ...],
        sequence: _Sequence,
        previous: tuple[Tensor, ...] = (),
        pass_index: int = 0,
    ) -> tuple[Tensor, ...]:
        for offset, i in enumerate(indices):
            layer = cast(_Layer, self.layers[i])
            messages = None
            if previous:
                # Both tables alternate two rows for each physical core layer.
                j = 2 * offset
                q_mlp = self.middle_cycle_cross_pass_queries
                kv = self.middle_cycle_cross_pass_kv_queries
                messages = torch.stack((q_mlp[j], kv[j], kv[j + 1], q_mlp[j + 1]))
            blocks = run_layer(
                self.checkpointing,
                layer,
                blocks[-1],
                blocks[:-1],
                sequence,
                self.attn_res.attn_queries[i - 1] if i else None,
                self.attn_res.mlp_queries[i],
                previous,
                messages,
                # Separate SR streams across passes and preserve them on replay.
                i + pass_index * len(self.layers),
                keep_input=layer.starts_block,
            )
        return blocks

    def forward(
        self,
        ids: Tensor,
        positions: Tensor,
        context_parallel: ContextShard | None = None,
        documents: tuple[int, ...] | None = None,
        *,
        images: ImageBatch | None = None,
        per_document: bool = False,
    ) -> Tensor:
        # All convolutions need adjacent tokens. Switch once around the stack.
        with contiguous_context(context_parallel, per_document=per_document) as layout:
            cp = layout.shard
            if images is not None and isinstance(cp, SegmentedShard):
                # The global image offsets still refer to the zigzag owners.
                hidden = self.embed_norm(self.embed(ids))
                hidden = layout.to_contiguous(images.inject(hidden, zigzag=True))
            else:
                hidden = self.embed_norm(self.embed(layout.to_contiguous(ids)))
                if images is not None:
                    hidden = images.inject(hidden)
            sequence = _Sequence(cp.position_ids if cp else positions, cp, documents)
            return layout.restore(self._decode(hidden, sequence))

    def _decode(self, hidden: Tensor, sequence: _Sequence) -> Tensor:
        blocks = (hidden,)
        start = 0
        if (loop := self.config.loop_config) is not None:
            prefix = self._layers(range(loop.core_start), blocks, sequence)
            core = range(loop.core_start, loop.core_end)
            previous = ()
            for pass_index in range(loop.num_passes):
                # Restart from the same prefix. Only sums written by the last
                # pass, including its final partial block, supply messages.
                blocks = self._layers(core, prefix, sequence, previous, pass_index)
                previous = blocks[len(prefix) :]
            start = loop.core_end
        blocks = self._layers(range(start, len(self.layers)), blocks, sequence)
        (output,) = _read(blocks, self.attn_res.output_query)
        return self.norm(output)
