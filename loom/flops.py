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

from torch import nn

from .layers import LoRALinear, RoutedMLP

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
        for slot, length in zip(adapter_slots, lengths, strict=True):
            if type(slot) is not int or not 0 <= slot < model.num_adapters:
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


def _project(c: FlopCount, layer: nn.Module, rows: int, dx: bool = True) -> bool:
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
    attn: nn.Module,
    rows: int,
    pairs: int,
    heads: int,
    dx: bool,
    *,
    mla: bool = False,
) -> bool:
    if mla:
        # MLA first compresses Q and KV. K's rotary slice bypasses kv_b_proj.
        q_latent = _project(c, attn.q_a_proj, rows, dx)
        q = _project(c, attn.q_b_proj, rows, q_latent)
        kv_latent = _project(c, attn.kv_a_proj_with_mqa, rows, dx)
        v = _project(c, attn.kv_b_proj, rows, kv_latent)
        k = kv_latent or v
        qk_dim, v_dim = attn.qk_head_dim, attn.v_head_dim
    else:
        q = _project(c, attn.q_proj, rows, dx)
        k = _project(c, attn.k_proj, rows, dx)
        v = _project(c, attn.v_proj, rows, dx)
        qk_dim = v_dim = attn.q_proj.out_features // heads

    # Count QK^T and PV only on mathematically visible pairs. Both operate on
    # the number of query heads, including when K/V heads are shared in GQA.
    qk = 2 * heads * pairs * qk_dim
    pv = 2 * heads * pairs * v_dim
    p = q or k
    c.forward += qk + pv
    c.backward_activation += qk * (int(q) + int(k)) + pv * (int(p) + int(v))
    return _project(c, attn.o_proj, rows, dx=p or v)


def _dense(c: FlopCount, mlp: nn.Module, rows: int, dx: bool) -> bool:
    for layer in mlp:
        if isinstance(layer, (nn.Linear, LoRALinear)):
            dx = _project(c, layer, rows, dx)
    return dx


def _gated_experts(
    c: FlopCount,
    rows: int,
    assignments: int,
    dx: bool,
    gate_elements: int,
    down_elements: int,
    gate_dw: bool,
    down_dw: bool,
    adapter: nn.Module | None,
) -> bool:
    intermediate = _gemm(c, assignments, gate_elements, dx, gate_dw)
    if adapter is not None:
        adapter = adapter.adapter_for_slot(_flop_slot.get())
    if adapter is not None and adapter.rank:
        reduced = _gemm(
            c, rows, adapter.gate_A.numel() + adapter.up_A.numel(), dx, True
        )
        intermediate = (
            _gemm(
                c,
                assignments,
                adapter.gate_B[0].numel() + adapter.up_B[0].numel(),
                reduced,
                True,
            )
            or intermediate
        )
    dx = _gemm(c, assignments, down_elements, intermediate, down_dw)
    if adapter is not None and adapter.rank:
        reduced = _gemm(c, assignments, adapter.down_A[0].numel(), intermediate, True)
        dx = _gemm(c, assignments, adapter.down_B.numel(), reduced, True) or dx
    return dx


def tiny_model_flops(model: nn.Module, lengths: Sequence[int]) -> FlopCount:
    rows, pairs = sum(lengths), _pairs(lengths)
    c = FlopCount()
    dx = model.token_embedding.weight.requires_grad
    for block in model.layers:
        dx = _attention(c, block.attn, rows, pairs, block.attn.heads, dx)
        if isinstance(block.mlp, RoutedMLP):
            dgate = _project(c, block.mlp.router.gate, rows, dx)
            dx = (
                _dense(c, block.mlp.experts[0], rows * block.mlp.router.top_k, dx)
                or dgate
            )
        else:
            dx = _dense(c, block.mlp, rows, dx)
    _project(c, model.lm_head, rows - len(lengths), dx)
    return c


def _swiglu(c: FlopCount, mlp: nn.Module, rows: int, dx: bool) -> bool:
    gate = _project(c, mlp.gate_proj, rows, dx)
    up = _project(c, mlp.up_proj, rows, dx)
    return _project(c, mlp.down_proj, rows, gate or up)


def transformers_model_flops(model: nn.Module, lengths: Sequence[int]) -> FlopCount:
    rows, c = sum(lengths), FlopCount()
    config = model.model.config
    mla = config.model_type == "deepseek_v3"
    dx = model.model.embed_tokens.weight.requires_grad
    for block in model.model.layers:
        attn, mlp = block.self_attn, block.mlp
        pairs = _pairs(lengths, getattr(attn, "sliding_window", None))
        dx = _attention(c, attn, rows, pairs, config.num_attention_heads, dx, mla=mla)
        if not mla:
            dgate = _project(c, mlp.router, rows, dx)
            experts = mlp.experts
            assignments = rows * mlp.router.top_k
            # GPT-OSS packs experts into [E, in, out]. Each assignment only
            # uses one slice of the fused gate/up and one of the down projection.
            if hasattr(experts, "logical_weight_elements"):
                down_elements = experts.logical_weight_elements // (
                    3 * experts.down_proj_blocks.size(0)
                )
                gate_elements = 2 * down_elements
                gate_dw = down_dw = False
            else:
                gate_elements = experts.gate_up_proj[0].numel()
                down_elements = experts.down_proj[0].numel()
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
        elif hasattr(mlp, "experts"):
            dgate = _project(c, mlp.gate, rows, dx)
            shared = _swiglu(c, mlp.shared_experts, rows, dx)
            dx = (
                _swiglu(c, mlp.experts[0], rows * mlp.gate.top_k, dx) or shared or dgate
            )
        else:
            dx = _swiglu(c, mlp, rows, dx)
    _project(c, model.lm_head, rows - len(lengths), dx)
    return c
