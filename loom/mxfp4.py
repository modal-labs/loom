"""Frozen GPT-OSS experts with the checkpoint's packed E2M1 values and E8M0 scales."""

import torch
from torch import nn
from torch.nn import functional as F


# Low nibble is the first coefficient in each byte. Each scale covers 32 coefficients.
_FP4_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def decode_weight(blocks, scales):
    """Return one temporary BF16 projection bank in [experts, out, in] order."""
    experts, outputs, groups, packed = blocks.shape
    if packed != 16 or scales.shape != blocks.shape[:-1]:
        raise ValueError("Invalid GPT-OSS MXFP4 block/scale shape")
    if (
        blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or blocks.device != scales.device
    ):
        raise ValueError("MXFP4 blocks and scales must be uint8 tensors on one device")
    if blocks.is_cuda:
        from .mxfp4_decode import decode_cuda

        return decode_cuda(blocks.contiguous(), scales.contiguous())
    table = torch.tensor(_FP4_VALUES, dtype=torch.bfloat16, device=blocks.device)
    nibbles = torch.stack((blocks & 15, blocks >> 4), dim=-1).long()
    values = table[nibbles]
    return torch.ldexp(values, (scales.int() - 127)[..., None, None]).reshape(
        experts, outputs, groups * 32
    )


def _grouped_mm(rows, weights, offsets):
    if rows.is_cuda:
        if not hasattr(F, "grouped_mm"):
            raise RuntimeError(
                "The packed GPT-OSS reference on CUDA requires torch.nn.functional.grouped_mm (available in the pinned Modal image)"
            )
        return F.grouped_mm(rows, weights, offs=offsets)
    # Small CPU reference and loader checks also work on Torch releases without
    # a native grouped GEMM on CPU. Empty experts have empty row groups.
    groups = torch.tensor_split(rows, offsets[:-1].tolist())
    return torch.cat([x @ w for x, w in zip(groups, weights, strict=True)])


class _PackedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, offsets, blocks, scales):
        ctx.save_for_backward(offsets, blocks, scales)
        return _grouped_mm(rows, decode_weight(blocks, scales).transpose(1, 2), offsets)

    @staticmethod
    def backward(ctx, grad):
        offsets, blocks, scales = ctx.saved_tensors
        # Save only the packed bank. Decode it again for the transposed input adjoint.
        return (
            _grouped_mm(grad.contiguous(), decode_weight(blocks, scales), offsets),
            None,
            None,
            None,
        )


def reference_projection(rows, offsets, blocks, scales):
    """Grouped BF16 forward and input adjoint with a transient decoded projection."""
    return _PackedProjection.apply(rows, offsets, blocks, scales)


class PackedExperts(nn.Module):
    """HF checkpoint names and raw storage, with a differentiable grouped reference."""

    projection_backend = "triton_decode_bf16_grouped_mm"

    def __init__(self, config, *, device=None):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.alpha = 1.702
        self.limit = getattr(config, "swiglu_limit", 7.0)
        for name, k, n in (
            ("gate_up_proj", self.hidden_size, 2 * self.intermediate_size),
            ("down_proj", self.intermediate_size, self.hidden_size),
        ):
            if k % 32:
                raise ValueError(
                    "A packed expert's input width must be divisible by 32"
                )
            shape = (self.num_experts, n, k // 32)
            self.register_buffer(
                name + "_blocks",
                torch.empty((*shape, 16), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                name + "_scales", torch.empty(shape, dtype=torch.uint8, device=device)
            )
            self.register_parameter(
                name + "_bias",
                nn.Parameter(
                    torch.empty(
                        (self.num_experts, n), dtype=torch.bfloat16, device=device
                    ),
                    requires_grad=False,
                ),
            )

    @property
    def logical_weight_elements(self):
        return 2 * (self.gate_up_proj_blocks.numel() + self.down_proj_blocks.numel())

    @property
    def precision_metadata(self):
        return {
            "resident_format": "mxfp4_e2m1_e8m0",
            "forward_arithmetic": "bf16",
            "input_gradient_arithmetic": "bf16",
            "projection_backend": self.projection_backend,
        }

    def forward(self, hidden_states, router_indices, routing_weights):
        states = hidden_states.reshape(-1, self.hidden_size)
        top_k = router_indices.shape[-1]
        assignments = router_indices.sort(dim=-1).values.flatten()
        experts, permutation = assignments.sort()
        tokens = permutation // top_k
        ends = torch.searchsorted(
            experts, torch.arange(1, self.num_experts + 1, device=experts.device)
        ).int()
        x = states.index_select(0, tokens)
        gate_up = reference_projection(
            x, ends, self.gate_up_proj_blocks, self.gate_up_proj_scales
        )
        gate_up = gate_up + self.gate_up_proj_bias.index_select(0, experts)
        gate, up = gate_up[:, ::2], gate_up[:, 1::2]
        adapter = getattr(self, "expert_lora", None)
        if adapter is not None:
            gate_delta, up_delta = adapter.gate_up(states, tokens, ends)
            gate, up = gate + gate_delta, up + up_delta
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.alpha)
        activated = (up + 1) * glu
        out = reference_projection(
            activated, ends, self.down_proj_blocks, self.down_proj_scales
        )
        out = out + self.down_proj_bias.index_select(0, experts)
        if adapter is not None:
            out = out + adapter.down(activated, ends)
        out = (out * routing_weights[tokens, experts, None]).to(states.dtype)
        ordered = (
            torch.empty_like(out)
            .index_copy_(0, permutation, out)
            .view(-1, top_k, self.hidden_size)
        )
        summed = ordered[:, 0]
        for i in range(1, top_k):
            summed = summed + ordered[:, i]
        return summed.reshape_as(hidden_states)
