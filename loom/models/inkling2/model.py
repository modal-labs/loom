"""Inkling 2 text training on the released mixed-precision MoE checkpoints."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.flops import FlopBatch, FlopCount
from loom.hardware import require_training_gpu
from loom.kernels.attention import AttentionBackend
from loom.kernels.rounding_rng import SeedGenerator
from loom.layers.context import contiguous_context
from loom.layers.linear import attach_configured_lora, linear_flops
from loom.layers.moe import MoEPlan, gated_moe_flops
from loom.layers.transformer import attention_flops
from loom.numerics import DType
from loom.parallelism import owned_expert_range
from loom.train import ActivationCheckpointing

from ..base import Model, _count_expert_rows
from .checkpoint import PRESETS, Inkling2Config
from .decoder import Decoder, _Layer
from .moe import MoE

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.layers.linear import LoRALinear
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard, ExpertParallel, Parallelism
    from loom.train import TrainingConfig


class Inkling2(Model):
    cp_attention_strategy = "all-gather"
    cp_attention_backend: AttentionBackend | None = None
    lora_attention_targets = ("wq_du", "wr_du", "gate_attn", "wk_dv", "wv_dv", "wo_ud")
    lora_unembed_target = "model.llm.unembed"
    expert_parallel: ExpertParallel | None = None
    ep_backend: str | None = None
    peer_tokens_per_rank = 0
    rounding_rng: SeedGenerator | None = None
    _grad_rng: SeedGenerator | None = None
    save_preactivation: DType | None = None

    def __init__(
        self, config: Inkling2Config, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.vocab_size = config.unpadded_vocab_size
        self.pad_token_id = 199999
        self.max_seq_len = config.model_max_length
        self.logit_softcap = config.final_logit_softcapping
        # Keep Spindle's native adapter paths, including model.llm.unembed.
        self.model = nn.Module()
        self.model.llm = Decoder(config, expert_range=expert_range)
        self.backbone.unembed = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.moe_plan: MoEPlan | None = None
        self.requires_grad_(False)

    @property
    def backbone(self) -> Decoder:
        return cast(Decoder, self.model.llm)

    @property
    def lm_head(self) -> nn.Linear | LoRALinear:
        return self.backbone.unembed

    def decoder_layers(self) -> Sequence[_Layer]:
        return cast(Sequence[_Layer], self.backbone.layers)

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs)

    def configure_context_parallel(
        self, *, backend: AttentionBackend = AttentionBackend.RELATIVE
    ) -> None:
        if backend != AttentionBackend.RELATIVE:
            raise ValueError("Inkling 2 requires relative attention")
        self.cp_attention_backend = backend

    def configure_training(self, config: TrainingConfig) -> None:
        if config.parallelism.efsdp > 1:
            raise ValueError("Inkling 2 requires unsharded local expert banks")
        if config.attention not in {AttentionBackend.AUTO, AttentionBackend.RELATIVE}:
            raise ValueError("Inkling 2 requires relative attention")
        if (
            config.experts not in ("auto", "eager")
            or config.fuse_dense
            or config.expert_compute != DType.BF16
        ):
            raise ValueError("Inkling 2 selects expert kernels by checkpoint layer")
        policy = config.activation_checkpointing
        cp = config.parallelism.cp
        tokens = config.microbatch_tokens
        for layer in self.decoder_layers():
            layer.attn.max_local_tokens = (tokens + cp - 1) // cp if tokens else None
        self.backbone.checkpointing = policy is ActivationCheckpointing.LAYER
        self.save_preactivation = policy.preactivation if policy else None
        if config.expert_grad_rounding not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        self._grad_rng = None
        device = self.lm_head.weight.device
        if (
            config.expert_grad_rounding == "stochastic"
            and device.type == "cuda"
            and require_training_gpu(device) == "blackwell"
        ):
            if self.rounding_rng is None:
                rank = dist.get_rank() if dist.is_initialized() else 0
                self.rounding_rng = SeedGenerator(torch.initial_seed() ^ rank, device)
            self._grad_rng = self.rounding_rng
        if config.parallelism.ep == 1:
            self._prepare_experts(None, None)

    def _prepare_experts(
        self, ep: ExpertParallel | None, peer_tokens: int | None
    ) -> None:
        self.close_expert_parallel()
        self.expert_parallel = ep
        for layer in self.decoder_layers():
            self.moe_plan = layer.mlp.prepare(
                ep,
                peer_tokens=peer_tokens,
                plan=self.moe_plan,
                save_preactivation=self.save_preactivation,
                grad_rng=self._grad_rng,
            )

    def configure_expert_parallel(
        self, ep: ExpertParallel, *, backend: str, tokens_per_rank: int | None = None
    ) -> None:
        self.ep_backend = backend
        self.expert_parallel = ep
        if backend == "torch":
            self._prepare_experts(ep, None)
        elif tokens_per_rank is not None:
            self.reserve_peer_workspace(tokens_per_rank)

    def reserve_peer_workspace(self, tokens_per_rank: int) -> None:
        """Grow the shared peer workspace collectively between batches."""
        if (
            self.ep_backend != "peer"
            or self.expert_parallel is None
            or tokens_per_rank < 1
        ):
            raise ValueError("a positive capacity and peer EP are required")
        if tokens_per_rank > self.peer_tokens_per_rank:
            self._prepare_experts(self.expert_parallel, tokens_per_rank)
            self.peer_tokens_per_rank = tokens_per_rank

    def close_expert_parallel(self) -> None:
        if self.moe_plan is not None:
            self.moe_plan.close()
            self.moe_plan = None
        self.peer_tokens_per_rank = 0

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, object]:
        banks = [layer.mlp.experts for layer in self.decoder_layers()]
        return {
            "resident_dtype": tuple(dict.fromkeys(b.w13_weight.format for b in banks)),
            "forward_arithmetic": tuple(dict.fromkeys(b.forward_dtype for b in banks)),
            "input_gradient_arithmetic": banks[0].backward_dtype,
            "experts_per_rank": banks[0].w13_weight.size(0),
            "router_score_dtype": DType.FP32,
            "expert_projection_weight_gradients": False,
        }

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(
            p
            for layer in self.decoder_layers()
            for p in layer.mlp.expert_sharded_parameters()
        )

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        if self.ep_backend == "peer" and not self.peer_tokens_per_rank:
            raise RuntimeError("reserve the peer workspace before the first forward")
        if context_parallel is not None:
            # All controllers need adjacent token halos. Switch once around the stack.
            with contiguous_context(context_parallel) as layout:
                cp = layout.shard
                assert cp is not None
                hidden = self.backbone(
                    layout.to_contiguous(input_ids), cp.position_ids, cp
                )
                return layout.restore(hidden)
        if packed is not None:
            positions = packed.position_ids
        else:
            positions = torch.arange(
                input_ids.size(1), device=input_ids.device
            ).expand_as(input_ids)
        documents = (
            packed.physical_lengths if packed is not None else (input_ids.size(1),)
        )
        return self.backbone(input_ids, positions, context_parallel, documents)

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        return _count_expert_rows(
            self,
            input_ids,
            [layer.mlp.gate for layer in self.decoder_layers()],
            self.backbone.config.n_routed_experts,
            indices_slot=0,
            packed=packed,
            context_parallel=context_parallel,
        )

    def flop_count(self, batch: FlopBatch) -> FlopCount:
        c = self.backbone.config
        h, heads = c.hidden_size, c.num_attention_heads
        loop = c.loop_config
        rank = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
        grad = batch.train_base
        count = FlopCount()
        for i in range(c.num_hidden_layers):
            local = i in c.local_layer_ids
            repeats = (
                loop.num_passes if loop and loop.core_start <= i < loop.core_end else 1
            )
            for step in range(repeats):
                attn = attention_flops(
                    batch,
                    width=h,
                    heads=heads,
                    kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    input_grad=grad,
                    window=c.sliding_window_size if local else None,
                )
                count += attn
                # Gate and relative query are adapted. The sink and dynamic convolution are frozen.
                for width in (heads * c.head_dim, heads * c.d_rel):
                    count += linear_flops(batch, h, width, input_grad=grad, rank=rank)
                extra = (
                    heads
                    if local
                    else heads + 2 * c.sconv_kernel_size * c.num_key_value_heads
                )
                count += linear_flops(batch, h, extra, input_grad=grad)
                if step and loop:
                    # Four cross-pass controllers, each with a down and two up projections.
                    count += linear_flops(
                        batch,
                        2 * h,
                        loop.gate_rank,
                        input_grad=grad,
                        rows=8 * batch.tokens,
                    )
                grad = bool(attn.backward)
                count += linear_flops(
                    batch,
                    c.d_rel,
                    c.rel_extent,
                    rows=batch.tokens * heads,
                    input_grad=grad,
                )
                count += gated_moe_flops(
                    batch,
                    width=h,
                    intermediate=c.intermediate_size,
                    experts=c.n_routed_experts,
                    top_k=c.num_experts_per_tok,
                    input_grad=grad,
                )
        return count + linear_flops(
            batch,
            h,
            self.vocab_size,
            input_grad=grad,
            rows=batch.tokens - len(batch.lengths),
            rank=batch.lora.rank if batch.lora and batch.lora.train_unembed else 0,
        )


@torch.no_grad()
def load_weights(model: Inkling2, directory: Path) -> None:
    """Stream just the text stack and locally owned expert rows from the pinned shards."""
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    dense = {
        key: p
        for key, p in model.named_parameters()
        if not isinstance(p, BlockScaledTensor)
    }
    by_shard: dict[str, list[str]] = {}
    for key, _ in model.named_parameters():
        if key not in index:
            raise ValueError(f"Missing Inkling 2 checkpoint parameter {key}")
        by_shard.setdefault(index[key], []).append(key)
    for shard, keys in by_shard.items():
        if Path(shard).name != shard:
            raise ValueError(f"Invalid Inkling 2 shard name: {shard}")
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            if not set(keys).issubset(reader.keys()):
                raise ValueError(f"Incomplete Inkling 2 checkpoint shard: {shard}")
            for key in keys:
                if key not in dense:
                    continue
                value = reader.get_tensor(key)
                if value.shape != dense[key].shape or value.dtype != dense[key].dtype:
                    raise ValueError(
                        f"Wrong Inkling 2 tensor shape or dtype for {key}: {value.shape} {value.dtype}"
                    )
                dense[key].copy_(value)
            for prefix in {k.rsplit(".", 1)[0] for k in keys if k not in dense}:
                mlp = model.get_submodule(prefix.removesuffix(".experts"))
                assert isinstance(mlp, MoE)
                mlp.load_experts(reader, prefix)


def build_inkling2(
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    weights: str,
    *,
    parallelism: Parallelism | None = None,
    directory: Path | None = None,
) -> Inkling2:
    if dtype != torch.bfloat16:
        raise ValueError("Inkling 2 uses BF16 activations")
    if parallelism and parallelism.efsdp > 1:
        raise ValueError("Inkling 2 requires unsharded local expert banks")
    if device.type != "meta":
        require_training_gpu(device)
        if weights != "pretrained":
            raise ValueError("Inkling 2 requires --weights pretrained")
    preset = PRESETS[name]
    interval = owned_expert_range(preset.config.n_routed_experts, parallelism)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Inkling2(preset.config, expert_range=interval)
    finally:
        torch.set_default_dtype(previous)
    model.base_model_name_or_path = str(directory) if directory else preset.checkpoint
    if directory is None:
        model.base_model_revision = preset.revision
    if device.type == "meta":
        return model
    if directory is None:
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(
                preset.checkpoint,
                revision=preset.revision,
                allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
            )
        )
    model.to_empty(device=device)
    load_weights(model, directory)
    return model
