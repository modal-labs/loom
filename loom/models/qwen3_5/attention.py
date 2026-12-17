"""Gated grouped-query attention with partial rotary embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.flops import FlopBatch, FlopCount
from loom.kernels.attention.cp_attention import context_parallel_attention
from loom.kernels.attention.rms_rope import rms_norm
from loom.layers.adapter_routing import current_adapter_routing
from loom.layers.linear import Linear, project_lora_qkv
from loom.layers.transformer import attention_flops

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard


class RMSNorm(nn.Module):
    """Qwen3.5 stores the offset from unit gain."""

    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor] | None = None) -> Tensor:
        return rms_norm(x, self.weight, self.eps, rotary=rotary, zero_centered=True)


def rotary_tables(
    positions: Tensor, width: int, theta: float, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    freqs = 1.0 / (
        theta
        ** (
            torch.arange(0, width, 2, dtype=torch.float32, device=positions.device)
            / width
        )
    )
    if positions.ndim == 3:
        # Qwen3.5 interleaves time, height and width over the 32 frequencies
        # (11, 11, 10). Text positions are identical on all three axes.
        axes = torch.arange(width // 2, device=positions.device) % 3
        phase = positions.movedim(0, -1).float().index_select(-1, axes) * freqs
    else:
        phase = positions.unsqueeze(-1).float() * freqs
    phase = torch.cat((phase, phase), dim=-1)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _gate(output: Tensor, gate: Tensor) -> Tensor:
    # Q and gate are interleaved by head. A fixed head width lets Inductor
    # vectorize the strided read and fuse the sigmoid with the multiply.
    if torch.compiler.is_compiling():
        torch._dynamo.mark_static(gate, -1)
        torch._dynamo.mark_static(output, -1)
    return output * gate.sigmoid()


_compiled_gate = torch.compile(
    _gate, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class Attention(nn.Module):
    def __init__(
        self, config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig | Qwen4ExpTextConfig
    ) -> None:
        super().__init__()
        h, d = config.hidden_size, config.head_dim
        q, kv = config.num_attention_heads * d, config.num_key_value_heads * d
        self.head_dim = d
        self.q_proj = Linear(h, 2 * q, bias=False)
        self.k_proj = Linear(h, kv, bias=False)
        self.v_proj = Linear(h, kv, bias=False)
        self.o_proj = Linear(q, h, bias=False)
        self.q_norm = RMSNorm(d, config.rms_norm_eps)
        self.k_norm = RMSNorm(d, config.rms_norm_eps)

    def project(
        self, x: Tensor, rotary: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        qg, k, v = project_lora_qkv(x, (self.q_proj, self.k_proj, self.v_proj))
        q, gate = qg.unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, -1)
        return (
            self.q_norm(q, rotary),
            self.k_norm(k.unflatten(-1, (-1, self.head_dim)), rotary),
            v.unflatten(-1, (-1, self.head_dim)),
            gate,
        )

    def project_output(self, output: Tensor, gate: Tensor) -> Tensor:
        apply_gate = _compiled_gate if gate.is_cuda else _gate
        return self.o_proj(apply_gate(output.view_as(gate), gate).flatten(-2))

    def forward(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        packed: PackedDocuments | None,
        cp: ContextShard | None,
    ) -> Tensor:
        q, k, v, gate = self.project(x, rotary)
        output = context_parallel_attention(
            q,
            k,
            v,
            group=cp.group if cp else None,
            packed=cp.packed if cp else packed,
            batch_invariant=torch.are_deterministic_algorithms_enabled()
            and current_adapter_routing() is not None,
        )
        return self.project_output(output, gate)


def gated_attention_flops(
    c: Qwen3_5TextConfig | Qwen3_5MoeTextConfig | Qwen4ExpTextConfig,
    batch: FlopBatch,
    input_grad: bool,
    *,
    window: int | None = None,
) -> FlopCount:
    rank = batch.lora.rank if batch.lora and batch.lora.train_attn else 0
    q = c.num_attention_heads * c.head_dim
    # Q and its output gate share one LoRA A projection.
    attn = attention_flops(
        batch,
        width=c.hidden_size,
        heads=c.num_attention_heads,
        kv_heads=c.num_key_value_heads,
        head_dim=c.head_dim,
        input_grad=input_grad,
        window=window,
    )
    attn += batch.gemm(
        batch.tokens,
        c.hidden_size,
        q,
        input_grad=input_grad,
        weight_grad=batch.train_base,
    )
    if rank:
        attn += batch.gemm(batch.tokens, rank, q, input_grad=True, weight_grad=True)
    return attn
