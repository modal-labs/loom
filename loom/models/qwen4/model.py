"""Qwen4's sparse decoder with parallel residual streams."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.host_memory import host_writer, shared_pinned_like
from loom.layers.gated_delta import GatedDeltaNet

from ..qwen3_5.attention import gated_attention_flops
from ..qwen3_5.model import Decoder, SequenceInputs
from ..qwen3_5.moe import SparseMoE
from ..qwen3_5.sparse import Qwen3_5Moe
from .attention import Attention
from .ple import PLE
from .residual import HyperConnection, inject

if TYPE_CHECKING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.multimodal import ImageBatch
    from loom.train import TrainingConfig


class Layer(nn.Module):
    def __init__(
        self, c: Qwen4ExpTextConfig, index: int, expert_range: tuple[int, int] | None
    ) -> None:
        super().__init__()
        self.ple = PLE(c) if c.ple_layer_ids and index + 1 in c.ple_layer_ids else None
        self.attn_hyper_connection = HyperConnection(c)
        self.mlp_hyper_connection = HyperConnection(c)
        assert c.layer_types is not None
        if c.layer_types[index] == "linear_attention":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = SparseMoE(c, expert_range=expert_range)

    def forward(self, hidden: Tensor, inputs: SequenceInputs) -> Tensor:
        cp = inputs.layout.shard
        if self.ple is not None:
            hidden = hidden + self.ple(hidden, inputs.ids, inputs.positions, cp)
        x, hidden, gates = self.attn_hyper_connection(hidden)
        if hasattr(self, "linear_attn"):
            update = self.linear_attn(x, packed=inputs.packed, context_parallel=cp)
        else:
            with inputs.layout.attention_input(x) as (rows, shard):
                update = self.self_attn(
                    rows, inputs.rotary, inputs.packed, shard, inputs.image_positions
                )
            update = inputs.layout.to_contiguous(update)
        hidden = inject(hidden, update, gates)
        x, hidden, gates = self.mlp_hyper_connection(hidden)
        return inject(hidden, self.mlp(x), gates)


class Qwen4Decoder(Decoder):
    def __init__(
        self, c: Qwen4ExpTextConfig, expert_range: tuple[int, int] | None
    ) -> None:
        layers = nn.ModuleList(
            Layer(c, i, expert_range) for i in range(c.num_hidden_layers)
        )
        super().__init__(c, layers)
        self.streams = c.hc_count
        self.hyper_connection_mixer = HyperConnection(c, use_combine=False)

    def embed(self, ids: Tensor, images: ImageBatch | None = None) -> Tensor:
        return super().embed(ids, images).repeat(1, 1, self.streams)

    def finish(self, hidden: Tensor) -> Tensor:
        return self.hyper_connection_mixer(hidden)[0]


class Qwen4Moe(Qwen3_5Moe):
    def __init__(self, decoder: Qwen4Decoder) -> None:
        super().__init__(decoder)
        self.host_parameter_names = tuple(
            f"{name}.ple_embedding.ngram_embedding.weight"
            for name, module in self.named_modules()
            if isinstance(module, PLE)
        )

    def requires_grad_(self, requires_grad: bool = True) -> Self:
        super().requires_grad_(requires_grad)
        # Hard group selection has no adjoint, and the n-gram table stays on the host.
        for module in self.modules():
            if isinstance(module, Attention):
                module.indexer.requires_grad_(False)
        for name in self.host_parameter_names:
            self.get_parameter(name).requires_grad_(False)
        return self

    def checkpoint_parts(self, device: torch.device) -> dict[str, dict[str, Tensor]]:
        # Load all shards straight into the final host allocation. Each GPU
        # only needs the rows of this frozen table selected by its own tokens.
        config = cast("Qwen4ExpTextConfig", self.backbone.config)
        parts = config.split_ngram_parts
        assert parts and config.ple_layer_ids
        (key,) = self.host_parameter_names
        prefix = key.removesuffix(".weight")
        table = self.get_submodule(prefix)
        assert isinstance(table, nn.Embedding)
        weight = (
            shared_pinned_like(table.weight, device)
            if device.type == "cuda"
            else torch.empty_like(table.weight, device="cpu")
        )
        table.weight = nn.Parameter(weight, requires_grad=False)
        if not host_writer(weight):
            return {key: {}}
        return {
            key: {
                f"{prefix}.shard_{i}.weight": part
                for i, part in enumerate(weight.chunk(parts))
            }
        }

    def configure_training(self, config: TrainingConfig) -> None:
        super().configure_training(config)
        # A caller using from_config or assigning a state dict can bypass the
        # streaming loader. Restore the host placement before replica or FSDP setup.
        device = self.backbone.embed_tokens.weight.device
        if device.type == "cuda":
            for name in self.host_parameter_names:
                table = self.get_submodule(name.removesuffix(".weight"))
                assert isinstance(table, nn.Embedding)
                if not table.weight.is_pinned():
                    host = shared_pinned_like(table.weight, device)
                    if host_writer(host):
                        host.copy_(table.weight.detach())
                    if dist.is_initialized():
                        dist.barrier()
                    table.weight = nn.Parameter(host, requires_grad=False)
        for module in self.modules():
            if isinstance(module, HyperConnection):
                module.recompute_read = (
                    config.activation_checkpointing is not None
                    and not config.activation_checkpointing.whole_layer
                )

    @classmethod
    def from_config(
        cls, config: Qwen4ExpTextConfig, expert_range: tuple[int, int] | None = None
    ) -> Qwen4Moe:
        return cls(Qwen4Decoder(config, expert_range))

    def _attention_flops(
        self,
        batch: FlopBatch,
        input_grad: bool,
    ) -> FlopCount:
        c = cast("Qwen4ExpTextConfig", self.backbone.config)
        budget, ratio = c.indexer_budget, c.indexer_compress_ratio
        heads, keys, dim = c.indexer_n_heads, c.indexer_kv_heads, c.indexer_head_dim
        assert budget and ratio and heads and keys and dim
        if max(batch.lengths) // ratio <= budget // ratio:
            return super()._attention_flops(batch, input_grad)
        # The indexer scores complete key groups. Partial tails remain visible
        # beyond the top-k budget. The discrete selection has no adjoint.
        tail = groups = 0
        for n in batch.lengths:
            blocks, left = divmod(n, ratio)
            groups += ratio * blocks * (blocks - 1) // 2 + blocks * (left + 1)
            blocks, left = divmod(max(0, n - budget), ratio)
            tail += blocks * ratio * (ratio - 1) // 2 + left * (left + 1) // 2
        index = batch.gemm(
            batch.tokens,
            c.hidden_size,
            (heads + keys) * dim,
            input_grad=False,
            weight_grad=False,
        )
        index += FlopCount(forward=2 * groups * heads * dim)
        extra = 4 * c.num_attention_heads * c.head_dim * tail
        attention = gated_attention_flops(c, batch, input_grad, window=budget)
        return (
            attention
            + index
            + FlopCount(
                forward=extra,
                backward_activation=2 * extra if attention.backward else 0,
            )
        )

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c = cast("Qwen4ExpTextConfig", self.backbone.config)
        count = super().flop_count(batch)
        width = c.hidden_size * c.hc_count
        # Two reads and writes per layer, plus the final read. The first read
        # precedes all adapters and never needs an input gradient.
        reads = 2 * c.num_hidden_layers + 1
        read = 4 * batch.tokens * width * c.hc_lowrank
        write = 2 * batch.tokens * width * c.hc_count
        work = reads * read + (reads - 1) * write
        # With Q/K/V/O alone the first trainable update may be several
        # layers into the decoder. Only later stream reads have an adjoint.
        frozen = 0 if batch.train_base else reads
        if batch.lora and not batch.forward_only:
            if batch.lora.train_mlp:
                frozen = 2
            if batch.lora.train_attn:
                assert c.layer_types is not None
                for i, kind in enumerate(c.layer_types):
                    if kind != "linear_attention" or self._gdn_rank(batch):
                        frozen = min(frozen, 2 * i + 1)
                        break
        count += FlopCount(
            forward=work,
            backward_activation=work - frozen * (read + write) if frozen < reads else 0,
            backward_weight=work if batch.train_base else 0,
        )
        if c.ple_layer_ids and c.ple_embed_dim:
            rows = batch.tokens * len(c.ple_layer_ids)
            count += batch.gemm(
                rows,
                c.ple_embed_dim,
                width + c.hidden_size,
                input_grad=False,
                weight_grad=batch.train_base,
            )
            count += batch.gemm(
                rows,
                width,
                c.ple_conv_kernel_size,
                input_grad=2 * (c.ple_layer_ids[0] - 1) >= frozen,
                weight_grad=batch.train_base,
            )
        return count
