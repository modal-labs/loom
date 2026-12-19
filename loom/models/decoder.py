"""Shared rotary attention and pre-norm text decoder."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from loom.layers.linear import Linear

from .base import Model, run_layer

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from loom.engine import PackedDocuments
    from loom.multimodal import ImageBatch
    from loom.parallelism import ContextShard
    from loom.train import ActivationCheckpointing


type Rotary = tuple[Tensor, Tensor]


class RotaryEmbedding(nn.Module):
    """Split-half tables shared by all layers in a microbatch."""

    def __init__(self, config: PretrainedConfig, device: torch.device) -> None:
        super().__init__()
        params = config.rope_parameters
        # Match checkpoint initialization on CPU and random initialization
        # on the requested device. CPU and CUDA pow differ near BF16 cutoffs.
        with torch.device("cpu" if device.type == "meta" else device):
            if params["rope_type"] == "default":
                dim = config.head_dim
                exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
                freq = 1.0 / (params["rope_theta"] ** exponents)
                self.gain = 1.0
            elif params["rope_type"] == "yarn":
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

                freq, self.gain = ROPE_INIT_FUNCTIONS["yarn"](config)
            else:
                raise ValueError(f"Unsupported rotary embedding {params['rope_type']}")
        # Fused RMSNorm + RoPE uses the table width as its rotary prefix.
        # GPT-OSS's joint Q/K kernel consumes one value per pair instead.
        if config.model_type in ("qwen3", "muse_glimmer_text"):
            freq = freq.repeat(2)
        self.inv_freq = nn.Buffer(freq, persistent=False)

    def forward(self, x: Tensor, positions: Tensor) -> Rotary:
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        return (angles.cos() * self.gain).to(x.dtype), (angles.sin() * self.gain).to(
            x.dtype
        )


def rotate(x: Tensor, tables: Rotary) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    cos, sin = (t[..., : a.size(-1)].unsqueeze(2) for t in tables)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    sinks: nn.Parameter | None

    def __init__(
        self, config: PretrainedConfig, index: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        width = config.hidden_size
        self.head_dim = config.head_dim
        q = config.num_attention_heads * self.head_dim
        kv = config.num_key_value_heads * self.head_dim
        bias = config.attention_bias
        self.q_proj = Linear(width, q, bias=bias, dtype=dtype)
        self.k_proj = Linear(width, kv, bias=bias, dtype=dtype)
        self.v_proj = Linear(width, kv, bias=bias, dtype=dtype)
        self.o_proj = Linear(q, width, bias=bias, dtype=dtype)
        self.sinks = None
        self.layer_type = config.layer_types[index]
        self.sliding_window = (
            config.sliding_window if self.layer_type == "sliding_attention" else None
        )

    def project(self, x: Tensor, tables: Rotary) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

    def forward(
        self,
        x: Tensor,
        tables: Rotary,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        q, k, v = self.project(x, tables)
        return self.o_proj(self.attend(q, k, v, packed, cp).flatten(-2))

    def attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        if q.device.type == "cpu" and cp is None and packed is None:
            return self._eager(q, k, v)

        from loom.kernels.attention.cp.causal import context_parallel_attention

        return context_parallel_attention(
            q,
            k,
            v,
            group=cp.group if cp else None,
            packed=cp.packed if cp else packed,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
        )

    def _eager(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Unpacked CPU reference, including GPT-OSS's BF16 sink softmax."""
        groups = q.size(2) // k.size(2)
        q = q.transpose(1, 2)
        k, v = (t.transpose(1, 2).repeat_interleave(groups, dim=1) for t in (k, v))
        scores = (q @ k.mT) * self.head_dim**-0.5
        pos = torch.arange(q.size(2), device=q.device)
        distance = pos[:, None] - pos
        scores.masked_fill_(distance < 0, -torch.inf)
        if self.sliding_window is not None:
            scores.masked_fill_(distance >= self.sliding_window, -torch.inf)
        if self.sinks is not None:
            sinks = self.sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
            logits = torch.cat((scores, sinks), -1)
            logits = logits - logits.max(-1, keepdim=True).values
            weights = logits.softmax(-1)[..., :-1]
        else:
            weights = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
        return (weights @ v).transpose(1, 2).contiguous()


class DecoderLayer[M: nn.Module](nn.Module):
    def __init__(
        self, attention: Attention, mlp: M, norm: Callable[[], nn.Module]
    ) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()

    def forward(
        self,
        x: Tensor,
        tables: Rotary,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), tables, packed, cp)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone[C: PretrainedConfig, M: nn.Module](nn.Module):
    def __init__(
        self,
        config: C,
        attention: Callable[[int], Attention],
        mlp: Callable[[], M],
        norm: Callable[[], nn.Module],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, dtype=dtype
        )
        self.layers = cast(
            Sequence[DecoderLayer[M]],
            nn.ModuleList(
                DecoderLayer(attention(i), mlp(), norm)
                for i in range(config.num_hidden_layers)
            ),
        )
        self.norm = norm()
        self.rotary_emb = RotaryEmbedding(config, device)

    def forward(
        self,
        ids: Tensor,
        packed: PackedDocuments | None,
        cp: ContextShard | None,
        checkpointing: ActivationCheckpointing | None,
    ) -> Tensor:
        if cp is not None:
            positions = cp.position_ids
        elif packed is not None:
            positions = packed.position_ids
        else:
            positions = torch.arange(ids.size(-1), device=ids.device)[None, :]
        x = self.embed_tokens(ids)
        tables = self.rotary_emb(x, positions)
        for layer in self.layers:
            x = run_layer(checkpointing, layer, x, tables, packed, cp)
        return self.norm(x)


class Decoder[C: PretrainedConfig, M: nn.Module](Model):
    cp_attention_strategy = "all-gather"
    checkpointing: ActivationCheckpointing | None = None
    lm_head: Linear

    def __init__(
        self,
        config: C,
        attention: Callable[[int], Attention],
        mlp: Callable[[], M],
        norm: Callable[[], nn.Module],
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if config.attention_dropout:
            raise ValueError("Loom attention requires zero dropout")
        self.pad_token_id = config.pad_token_id or 0
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_position_embeddings
        # Preserve the released parameter names for safetensors and LoRA snapshots.
        with torch.device(device):
            self.model = Backbone(
                config, attention, mlp, norm, torch.device(device), dtype
            )
            self.lm_head = Linear(
                config.hidden_size, config.vocab_size, bias=False, dtype=dtype
            )
            for module in self.modules():
                if isinstance(module, (Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=config.initializer_range)
                    if isinstance(module, Linear) and module.bias is not None:
                        nn.init.zeros_(module.bias)
                    if (
                        isinstance(module, nn.Embedding)
                        and module.padding_idx is not None
                    ):
                        nn.init.zeros_(module.weight[module.padding_idx])
        self.tie_weights()

    def tie_weights(self) -> None:
        if self.model.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def backbone(self) -> Backbone[C, M]:
        return self.model

    def decoder_layers(self) -> Sequence[DecoderLayer[M]]:
        return self.model.layers

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
        images: ImageBatch | None = None,
    ) -> Tensor:
        if images is not None:
            raise ValueError(f"{type(self).__name__} does not support image features")
        return self.model(input_ids, packed, context_parallel, self.checkpointing)

    def load_safetensors(
        self,
        checkpoint: str | Path,
        device: torch.device,
        *,
        revision: str | None = None,
        strict_dtype: bool = False,
    ) -> None:
        """Materialize a meta decoder from a local or pinned Hub checkpoint."""
        if revision is not None:
            from huggingface_hub import snapshot_download

            checkpoint = snapshot_download(
                str(checkpoint),
                revision=revision,
                allow_patterns=["model*.safetensors", "model.safetensors.index.json"],
            )
        directory = Path(checkpoint)
        from safetensors import safe_open

        index = directory / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
        files = set(shards.values()) if shards is not None else {"model.safetensors"}
        schema = self.state_dict()
        state = {}
        tied = self.model.config.tie_word_embeddings
        for shard in sorted(files):
            if Path(shard).name != shard:
                raise ValueError(f"Invalid {type(self).__name__} shard name: {shard}")
            with safe_open(directory / shard, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    if key not in schema or (
                        shards is not None and shards.get(key) != shard
                    ):
                        raise ValueError(
                            f"Unexpected {type(self).__name__} tensor {key} in {shard}"
                        )
                    value = self.convert_hf_weight(key, reader.get_tensor(key))
                    expected = schema[key]
                    # Official releases use BF16 scales. Loom stores them in FP32.
                    if (
                        key.endswith(".weight_scale_inv")
                        and value.dtype == torch.bfloat16
                    ):
                        value = value.float()
                    if not strict_dtype and value.is_floating_point():
                        value = value.to(expected.dtype)
                    if value.shape != expected.shape or value.dtype != expected.dtype:
                        raise ValueError(
                            f"Invalid {type(self).__name__} tensor {key}: {value.dtype} {value.shape}, "
                            f"expected {expected.dtype} {expected.shape}"
                        )
                    if tied and key == "lm_head.weight":
                        continue
                    state[key] = value.to(device).contiguous()
        # The Qwen3 4B release includes both keys. Local HF saves may omit the tied head.
        if tied and "model.embed_tokens.weight" in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        if missing := schema.keys() - state.keys():
            raise ValueError(
                f"Missing {type(self).__name__} checkpoint tensors: {sorted(missing)}"
            )
        self.load_state_dict(state, strict=True, assign=True)
        self.tie_weights()
        self.to(device)
