"""Useful model FLOPs for one forward/backward on real (unpadded) sequences.

Count two FLOPs per multiply-add. Each block processes S input rows. Both head
implementations receive credit for S-1 next-token predictions. Padding, unused
last-position logits, recompute, optimizer, communication, lookup and elementwise
work are excluded. Counts model full training and the active adapter graph.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn

from .layers import LoRALinear, RoutedMLP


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
    model: nn.Module, sequence_lengths: Sequence[int]
) -> FlopCount | None:
    """Ask the provider for useful FLOPs. Supply each real sequence length once."""
    estimator = getattr(model, "estimate_flops", None)
    if estimator is None:
        return None
    lengths = tuple(sequence_lengths)
    if not lengths or any(type(s) is not int or s < 2 for s in lengths):
        raise ValueError("Expected real sequence lengths of at least two tokens")
    count = estimator(lengths)
    if not isinstance(count, FlopCount):
        raise TypeError("estimate_flops(sequence_lengths) must return a FlopCount")
    if any(
        type(n) is not int or n < 0
        for n in (count.forward, count.backward_activation, count.backward_weight)
    ):
        raise ValueError("FLOP counts must be nonnegative integers")
    return count


def _pairs(lengths, window=None):
    # In windowed causal attention, each row sees at most W keys including itself.
    pairs = 0
    for length in lengths:
        visible = length if window is None else min(window, length)
        pairs += visible * (visible + 1) // 2 + (length - visible) * visible
    return pairs


def _gemm(c, rows, matrix_elements, dx, dw):
    work = 2 * rows * matrix_elements
    c.forward += work
    c.backward_activation += work * dx
    c.backward_weight += work * dw
    return dx or dw


def _project(c, layer, rows, dx=True):
    grad = _gemm(c, rows, layer.weight.numel(), dx, layer.weight.requires_grad)
    if isinstance(layer, LoRALinear):
        # A consumes the same input as the base. B's input needs an adjoint even
        # at the first adapted layer because A is trainable.
        a = _project(c, layer.lora_A, rows, dx)
        b = _project(c, layer.lora_B, rows, a)
        grad = grad or b
    return grad


def _attention(c, attn, rows, pairs, heads, dx, *, mla=False):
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
    _project(c, attn.o_proj, rows, dx=p or v)


def _dense(c, mlp, rows):
    for layer in mlp:
        if isinstance(layer, nn.Linear):
            _project(c, layer, rows)


def tiny_model_flops(model, lengths) -> FlopCount:
    rows, pairs = sum(lengths), _pairs(lengths)
    c = FlopCount()
    for idx, block in enumerate(model.layers):
        # Frozen embeddings cut the graph before the first attention projections.
        dx = idx > 0 or model.token_embedding.weight.requires_grad
        _attention(c, block.attn, rows, pairs, block.attn.heads, dx)
        if isinstance(block.mlp, RoutedMLP):
            _project(c, block.mlp.router.gate, rows)
            _dense(c, block.mlp.experts[0], rows * block.mlp.router.top_k)
        else:
            _dense(c, block.mlp, rows)
    _project(c, model.lm_head, rows - len(lengths))
    return c


def _swiglu(c, mlp, rows):
    for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        _project(c, layer, rows)


def transformers_model_flops(model, lengths) -> FlopCount:
    rows, c = sum(lengths), FlopCount()
    config = model.model.config
    mla = config.model_type == "deepseek_v3"
    for idx, block in enumerate(model.model.layers):
        attn, mlp = block.self_attn, block.mlp
        pairs = _pairs(lengths, getattr(attn, "sliding_window", None))
        dx = idx > 0 or model.model.embed_tokens.weight.requires_grad
        _attention(c, attn, rows, pairs, config.num_attention_heads, dx, mla=mla)
        if not mla:
            _project(c, mlp.router, rows)
            experts = mlp.experts
            assignments = rows * mlp.router.top_k
            # GPT-OSS packs experts into [E, in, out]. Each assignment only
            # uses one slice of the fused gate/up and one of the down projection.
            if hasattr(experts, "logical_weight_elements"):
                _gemm(
                    c,
                    assignments,
                    experts.logical_weight_elements // config.num_local_experts,
                    True,
                    False,
                )
            else:
                for w in (experts.gate_up_proj, experts.down_proj):
                    _gemm(
                        c,
                        assignments,
                        w.numel() // config.num_local_experts,
                        True,
                        w.requires_grad,
                    )
            adapter = getattr(experts, "expert_lora", None)
            if adapter is not None:
                # Shared gate/up A project each token once before dispatch.
                # All inner factors and the shared down B run on routed rows.
                shared_input = adapter.gate_A.numel() + adapter.up_A.numel()
                expert_inner = (
                    adapter.gate_B[0].numel()
                    + adapter.up_B[0].numel()
                    + adapter.down_A[0].numel()
                )
                _gemm(c, rows, shared_input, True, True)
                _gemm(c, assignments, expert_inner + adapter.down_B.numel(), True, True)
        elif hasattr(mlp, "experts"):
            _project(c, mlp.gate, rows)
            _swiglu(c, mlp.shared_experts, rows)
            _swiglu(c, mlp.experts[0], rows * mlp.gate.top_k)
        else:
            _swiglu(c, mlp, rows)
    _project(c, model.lm_head, rows - len(lengths))
    return c
