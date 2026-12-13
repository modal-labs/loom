"""Useful model FLOPs for one forward/backward on real (unpadded) sequences.

Count two FLOPs per multiply-add. Each block processes S input rows. Both head
implementations receive credit for S-1 next-token predictions. Padding, unused
last-position logits, recompute, optimizer, communication, lookup and elementwise
work are excluded. Counts model full training and the active adapter graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from torch import nn

from .layers import LoRALinear

if TYPE_CHECKING:
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssAttention,
        GptOssTopKRouter,
    )

    from .layers.expert_lora import ExpertLoRA
    from .models.gpt_oss import GptOssLM

_flop_slot: ContextVar[int] = ContextVar("loom_flop_slot", default=0)


@dataclass
class FlopCount:
    forward: int = 0
    backward_activation: int = 0
    backward_weight: int = 0

    @property
    def backward(self) -> int:
        return self.backward_activation + self.backward_weight

    @property
    def total(self) -> int:
        return self.forward + self.backward


def estimate_model_flops(
    model: nn.Module,
    sequence_lengths: Sequence[int],
    *,
    adapter_slots: Sequence[int] | None = None,
) -> FlopCount | None:
    """Ask the provider for useful FLOPs. Supply each real sequence length once."""
    estimator = getattr(model, "estimate_flops", None)
    if estimator is None:
        return None
    lengths = tuple(sequence_lengths)
    if not lengths or any(type(s) is not int or s < 2 for s in lengths):
        raise ValueError("Expected real sequence lengths of at least two tokens")
    if adapter_slots is not None:
        grouped: dict[int, list[int]] = {}
        num_adapters = getattr(model, "num_adapters", 0)
        for slot, length in zip(adapter_slots, lengths, strict=True):
            if type(slot) is not int or not 0 <= slot < num_adapters:
                raise ValueError(
                    "FLOP accounting requires a valid adapter slot per document"
                )
            grouped.setdefault(slot, []).append(length)
        count = FlopCount()
        for slot, slot_lengths in grouped.items():
            token = _flop_slot.set(slot)
            try:
                part = estimator(slot_lengths)
            finally:
                _flop_slot.reset(token)
            count.forward += part.forward
            count.backward_weight += part.backward_weight
            count.backward_activation += part.backward_activation
    else:
        count = estimator(lengths)
    if not isinstance(count, FlopCount):
        raise TypeError("estimate_flops(sequence_lengths) must return a FlopCount")
    if any(
        type(n) is not int or n < 0
        for n in (count.forward, count.backward_activation, count.backward_weight)
    ):
        raise ValueError("FLOP counts must be nonnegative integers")
    return count


def _pairs(lengths: Sequence[int], window: int | None = None) -> int:
    # In windowed causal attention, each row sees at most W keys including itself.
    pairs = 0
    for length in lengths:
        visible = length if window is None else min(window, length)
        pairs += visible * (visible + 1) // 2 + (length - visible) * visible
    return pairs


def _gemm(c: FlopCount, rows: int, matrix_elements: int, dx: bool, dw: bool) -> bool:
    work = 2 * rows * matrix_elements
    c.forward += work
    c.backward_activation += work * dx
    c.backward_weight += work * dw
    return dx or dw


def _project(
    c: FlopCount,
    layer: nn.Linear | LoRALinear | GptOssTopKRouter,
    rows: int,
    dx: bool = True,
) -> bool:
    grad = _gemm(c, rows, layer.weight.numel(), dx, layer.weight.requires_grad)
    if isinstance(layer, LoRALinear):
        # A consumes the same input as the base. B's input needs an adjoint even
        # at the first adapted layer because A is trainable.
        adapter = layer.adapter_for_slot(_flop_slot.get())
        a = _project(c, adapter.lora_A, rows, dx)
        b = _project(c, adapter.lora_B, rows, a)
        grad = grad or b
    return grad


def _attention(
    c: FlopCount,
    attn: GptOssAttention,
    rows: int,
    pairs: int,
    heads: int,
    dx: bool,
) -> bool:
    q = _project(c, attn.q_proj, rows, dx)
    k = _project(c, attn.k_proj, rows, dx)
    v = _project(c, attn.v_proj, rows, dx)
    dim = attn.q_proj.out_features // heads

    # Count QK^T and PV only on mathematically visible pairs. Both operate on
    # the number of query heads, including when K/V heads are shared in GQA.
    work = 2 * heads * pairs * dim
    p = q or k
    c.forward += 2 * work
    c.backward_activation += work * (int(q) + int(k) + int(p) + int(v))
    return _project(c, attn.o_proj, rows, dx=p or v)


def _gated_experts(
    c: FlopCount,
    rows: int,
    assignments: int,
    dx: bool,
    gate_elements: int,
    down_elements: int,
    gate_dw: bool,
    down_dw: bool,
    adapter: ExpertLoRA | None,
) -> bool:
    intermediate = _gemm(c, assignments, gate_elements, dx, gate_dw)
    if adapter is not None:
        adapter = adapter.adapter_for_slot(_flop_slot.get())
    if adapter is not None and adapter.rank:
        reduced = _gemm(
            c, rows, adapter.gate_A.numel() + adapter.up_A.numel(), dx, True
        )
        # Indexing an FSDP-sharded expert tensor can all-gather it. Only the
        # logical shape of a single expert is needed for FLOP accounting.
        intermediate = (
            _gemm(
                c,
                assignments,
                prod(adapter.gate_B.shape[1:]) + prod(adapter.up_B.shape[1:]),
                reduced,
                True,
            )
            or intermediate
        )
    dx = _gemm(c, assignments, down_elements, intermediate, down_dw)
    if adapter is not None and adapter.rank:
        reduced = _gemm(
            c, assignments, prod(adapter.down_A.shape[1:]), intermediate, True
        )
        dx = _gemm(c, assignments, adapter.down_B.numel(), reduced, True) or dx
    return dx


def gpt_oss_model_flops(model: GptOssLM, lengths: Sequence[int]) -> FlopCount:
    rows, c = sum(lengths), FlopCount()
    config = model.model.config
    dx = model.model.embed_tokens.weight.requires_grad
    for block in model.model.layers:
        attn, mlp = block.self_attn, block.mlp
        pairs = _pairs(lengths, getattr(attn, "sliding_window", None))
        dx = _attention(c, attn, rows, pairs, config.num_attention_heads, dx)
        dgate = _project(c, mlp.router, rows, dx)
        experts = mlp.experts
        assignments = rows * mlp.router.top_k
        # Count one expert per assignment using the logical parameter shapes.
        gate_elements = prod(experts.gate_up_proj.shape[1:])
        down_elements = prod(experts.down_proj.shape[1:])
        gate_dw = experts.gate_up_proj.requires_grad
        down_dw = experts.down_proj.requires_grad
        dx = (
            _gated_experts(
                c,
                rows,
                assignments,
                dx,
                gate_elements,
                down_elements,
                gate_dw,
                down_dw,
                getattr(experts, "expert_lora", None),
            )
            or dgate
        )
    _project(c, model.lm_head, rows - len(lengths), dx)
    return c
