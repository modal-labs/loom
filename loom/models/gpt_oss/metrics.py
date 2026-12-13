"""GPT-OSS model FLOPs, expert arithmetic and resident weight storage."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import TYPE_CHECKING, Any

from torch import nn
from torch.distributed.tensor import DTensor

from loom.flops import FlopCount, current_flop_slot
from loom.hardware import training_gpu_family
from loom.layers import LoRALinear

from .packed import PackedExperts

if TYPE_CHECKING:
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssAttention,
        GptOssTopKRouter,
    )

    from loom.layers.expert_lora import ExpertLoRA

    from .model import GptOssLM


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
        adapter = layer.adapter_for_slot(current_flop_slot())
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
        adapter = adapter.adapter_for_slot(current_flop_slot())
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


def estimate_flops(model: GptOssLM, lengths: Sequence[int]) -> FlopCount:
    rows, c = sum(lengths), FlopCount()
    config = model.backbone.config
    dx = model.backbone.embed_tokens.weight.requires_grad
    for block in model.decoder_layers():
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


def expert_precision(model: GptOssLM, backend: str, pretrained: bool) -> dict[str, Any]:
    banks = model.expert_banks()
    projection_tensors = [
        w for bank in banks for w in (bank.gate_up_proj, bank.down_proj)
    ]
    logical_elements = sum(w.numel() for w in projection_tensors)
    packed = [bank for bank in banks if isinstance(bank, PackedExperts)]
    if packed:
        if len(packed) != len(banks):
            raise ValueError("GPT-OSS expert precision requires uniform expert storage")
        metadata = packed[0].precision_metadata
        metadata["weight_decode"] = (
            "native_blockscaled_mma"
            if packed[0].forward_dtype != "bf16"
            else "inside_gemm_tile"
            if backend == "fused-tiles"
            else "temporary_bf16_projection"
        )
        resident_bytes = sum(bank.resident_projection_bytes for bank in packed)
    else:
        resident_bytes = sum(
            w.to_local().nbytes if isinstance(w, DTensor) else w.nbytes
            for w in projection_tensors
        )
        dtype = str(projection_tensors[0].dtype).removeprefix("torch.")
        metadata = {
            "resident_format": dtype,
            "forward_arithmetic": dtype,
            "input_gradient_arithmetic": dtype,
            "projection_backend": backend,
        }
    ep = model.expert_parallel
    if (
        model.ep_backend == "peer"
        and training_gpu_family(banks[0].down_proj_bias.device) == "hopper"
    ):
        metadata["projection_backend"] = (
            "hopper_peer_transient_bf16" if packed else "hopper_peer_bf16"
        )
    degree = ep.group.size() if ep is not None else 1
    sharded = set(model.expert_sharded_parameters()) if ep is not None else set()
    logical_elements *= degree
    metadata.update(
        experts_per_rank=banks[0].down_proj_bias.shape[0],
        router_weight_dtype=str(model.decoder_layers()[0].mlp.router.weight.dtype),
        # The pinned GPT-OSS router passes its projection dtype to top-k softmax.
        router_score_dtype=str(model.decoder_layers()[0].mlp.router.weight.dtype),
        checkpoint_format="mxfp4_e2m1_e8m0" if pretrained else None,
        logical_projection_elements=logical_elements,
        resident_projection_bytes=resident_bytes,
        expert_projection_weight_gradients=banks[0].gate_up_proj.requires_grad,
        expert_adapter_parameters=sum(
            p.numel() * (degree if p in sharded else 1)
            for bank in banks
            if hasattr(bank, "expert_lora")
            for p in bank.expert_lora.parameters()
        ),
    )
    return metadata
