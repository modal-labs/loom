"""Training backends for the GPT-OSS expert bank and its checkpoint layout."""

from types import MethodType

import torch
from torch import Tensor
from torch.nn import functional as F


def _dense_forward(self, hidden_states, router_indices, routing_weights, matmul):
    """Use the original [expert, in, out] parameters and the HF top-k router scores."""
    states = hidden_states.reshape(-1, self.hidden_size)
    top_k = router_indices.size(1)
    # HF accumulates into BF16 in ascending expert order. Keep that order per
    # token, then sort the assignments globally to form contiguous expert groups.
    assignments = router_indices.sort(dim=1).values.flatten()
    expert_ids, permutation = assignments.sort()
    token_ids = permutation // top_k
    boundaries = torch.arange(1, self.num_experts + 1, device=states.device)
    offsets = torch.searchsorted(expert_ids, boundaries).int()
    x = states.index_select(0, token_ids)
    gate_up = matmul(x, self.gate_up_proj, offs=offsets)
    gate_up = gate_up + self.gate_up_proj_bias.index_select(0, expert_ids)
    gate, up = gate_up[:, ::2], gate_up[:, 1::2]
    adapter = getattr(self, "expert_lora", None)
    if adapter is not None:
        gate_delta, up_delta = adapter.gate_up(states, token_ids, offsets)
        gate, up = gate + gate_delta, up + up_delta
    gate = gate.clamp(max=self.limit)
    up = up.clamp(min=-self.limit, max=self.limit)
    glu = gate * torch.sigmoid(gate * self.alpha)
    activated = (up + 1) * glu
    y = matmul(activated, self.down_proj, offs=offsets)
    y = y + self.down_proj_bias.index_select(0, expert_ids)
    if adapter is not None:
        y = y + adapter.down(activated, offsets)
    y = (y * routing_weights[token_ids, expert_ids, None]).to(states.dtype)
    by_token = (
        torch.empty_like(y)
        .index_copy_(0, permutation, y)
        .view(-1, top_k, self.hidden_size)
    )
    result = by_token[:, 0]
    for slot in range(1, top_k):
        result = result + by_token[:, slot]
    return result.reshape_as(hidden_states)


def grouped_forward(self, hidden_states, router_indices, routing_weights):
    return _dense_forward(
        self, hidden_states, router_indices, routing_weights, F.grouped_mm
    )


def eager_adapter_forward(self, hidden_states, router_indices, routing_weights):
    from ..kernels.grouped_linear import split_mm

    return _dense_forward(
        self, hidden_states, router_indices, routing_weights, split_mm
    )


def cute_forward(self, hidden_states, router_indices, routing_weights):
    from .moe import routed_moe

    adapter = getattr(self, "expert_lora", None)
    factors = None
    if adapter is not None:
        if any(dtype != torch.bfloat16 for dtype in adapter.compute_dtypes.values()):
            raise ValueError("CuTe GPT-OSS expert LoRA requires BF16 operand compute")
        factors = (
            adapter.gate_A,
            adapter.gate_B,
            adapter.up_A,
            adapter.up_B,
            adapter.down_A,
            adapter.down_B,
        )
    # HF stores [expert,input,output] and a dense score matrix with one
    # column per expert. Pass views of the original parameters so their HF
    # checkpoint keys, optimizer identities and autograd edges stay intact.
    active_scores = routing_weights.gather(1, router_indices)
    with torch.autocast(hidden_states.device.type, enabled=False):
        out = routed_moe(
            hidden_states.reshape(-1, self.hidden_size),
            router_indices,
            active_scores,
            self.gate_up_proj.mT,
            self.down_proj.mT,
            backend="cute",
            activation="gpt_oss",
            gate_up_bias=self.gate_up_proj_bias,
            down_bias=self.down_proj_bias,
            lora=factors,
        )
    return out.reshape_as(hidden_states)


def configure_experts(backbone, backend: str):
    banks = [layer.mlp.experts for layer in backbone.layers]
    if backend == "eager":
        for bank in banks:
            if getattr(bank.forward, "__func__", None) in (
                grouped_forward,
                cute_forward,
            ) or getattr(bank, "projection_backend", None) in {
                "triton_packed_grouped_bf16_fused",
                "mxfp4_transient_bf16_grouped_mm_fused",
            }:
                if hasattr(bank, "expert_lora") and hasattr(bank, "gate_up_proj"):
                    bank.forward = MethodType(eager_adapter_forward, bank)
                else:
                    del bank.forward
                if hasattr(bank, "projection_backend"):
                    bank.projection_backend = "triton_decode_bf16_grouped_mm"
        return
    if backend in {"fused", "fused-tiles"}:
        from .mxfp4 import PackedExperts

        if not all(isinstance(bank, PackedExperts) for bank in banks):
            raise ValueError(
                "fused GPT-OSS experts require resident packed MXFP4 weights"
            )
        if backend == "fused":
            from ..kernels.mxfp4_moe import fused_forward as forward

            label = "mxfp4_transient_bf16_grouped_mm_fused"
        else:
            from ..kernels.mxfp4_moe import tile_fused_forward as forward

            label = "triton_packed_grouped_bf16_fused"
        for bank in banks:
            bank.forward = MethodType(forward, bank)
            bank.projection_backend = label
        return
    if backend not in {"grouped", "cute"}:
        raise ValueError(
            "GPT-OSS experts must be eager, grouped, cute, fused or fused-tiles"
        )
    if backend == "grouped" and any(
        p.requires_grad for bank in banks for p in bank.parameters(recurse=False)
    ):
        raise ValueError("grouped GPT-OSS experts require frozen expert weights (LoRA)")
    for bank in banks:
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(bank, name, None)
            if (
                not isinstance(weight, Tensor)
                or weight.device.type != "cuda"
                or weight.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"{backend} GPT-OSS experts require resident BF16 CUDA weights"
                )
        if backend == "cute":
            if torch.cuda.get_device_capability(bank.gate_up_proj.device)[0] != 10:
                raise ValueError(
                    "CuTe GPT-OSS experts require a Blackwell SM100/SM103 GPU"
                )
            if (bank.alpha, bank.limit) != (1.702, 7.0):
                raise ValueError(
                    "CuTe GPT-OSS activation requires alpha=1.702 and limit=7"
                )
    if backend == "cute":
        for bank in banks:
            bank.forward = MethodType(cute_forward, bank)
        return
    if not callable(getattr(F, "grouped_mm", None)):
        raise ValueError(
            "grouped GPT-OSS experts require torch.nn.functional.grouped_mm"
        )
    for bank in banks:
        bank.forward = MethodType(grouped_forward, bank)
