"""GPT-OSS routed expert LoRA with hidden-side factors shared across experts."""

from math import sqrt
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .tracing import adapter_range


def split_mm(rows, bank, *, offs):
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([part @ matrix for part, matrix in zip(parts, bank, strict=True)])


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, ends):
        ctx.save_for_backward(x, weights, ends)
        return F.grouped_mm(x, weights.transpose(1, 2), offs=ends)

    @staticmethod
    def backward(ctx, grad):
        # A sliced/interleaved caller can supply a non-GEMM-compatible stride.
        x, weights, ends = ctx.saved_tensors
        grad = grad.contiguous()
        with adapter_range("expert_grouped_backward"):
            dx = (
                F.grouped_mm(grad, weights, offs=ends)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = F.grouped_mm(grad.T, x, offs=ends) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _expert_linear(x, weights, ends):
    """Apply [expert, out, in] to sorted rows; never gather a matrix per row."""
    w = weights.to(x.dtype)
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        # Grouped BF16 GEMMs require 16-byte aligned strides. Pad odd ranks
        # inside the operation; the registered parameters retain their real rank.
        outputs = w.size(1)
        pad_in, pad_out = (-w.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_in, 0, pad_out))
        if pad_in:
            x = F.pad(x, (0, pad_in))
        return _GroupedLinear.apply(x.contiguous(), w.contiguous(), ends)[:, :outputs]
    return split_mm(x, w.transpose(1, 2), offs=ends)


class ExpertLoRA(nn.Module):
    """Six ordinary FP32 factors. A maps in -> rank and B maps rank -> out."""

    def __init__(self, hidden, intermediate, experts, rank, device):
        super().__init__()
        self.rank = self.lora_alpha = rank
        kw = dict(device=device, dtype=torch.float32)
        self.gate_A = nn.Parameter(torch.empty(rank, hidden, **kw))
        self.up_A = nn.Parameter(torch.empty(rank, hidden, **kw))
        self.gate_B = nn.Parameter(torch.zeros(experts, intermediate, rank, **kw))
        self.up_B = nn.Parameter(torch.zeros(experts, intermediate, rank, **kw))
        self.down_A = nn.Parameter(torch.empty(experts, rank, intermediate, **kw))
        self.down_B = nn.Parameter(torch.zeros(hidden, rank, **kw))
        nn.init.uniform_(self.gate_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.up_A, -1 / sqrt(hidden), 1 / sqrt(hidden))
        nn.init.uniform_(self.down_A, -1 / sqrt(intermediate), 1 / sqrt(intermediate))

    def gate_up(self, states, token_ids, ends):
        with adapter_range("expert_gate_up"):
            # Compute both shared factors before top-k expansion. dA saves one
            # original token tensor rather than a copy of every dispatched row.
            outer = torch.cat((self.gate_A, self.up_A)).to(states.dtype)
            reduced = F.linear(states, outer).index_select(0, token_ids)
            gate, up = reduced.split(self.rank, dim=1)
            return _expert_linear(gate, self.gate_B, ends), _expert_linear(
                up, self.up_B, ends
            )

    def down(self, activated, ends):
        with adapter_range("expert_down"):
            reduced = _expert_linear(activated, self.down_A, ends)
            return F.linear(reduced, self.down_B.to(activated.dtype))


def attach_expert_lora(bank, rank):
    """Attach to a frozen GPT-OSS expert bank without replacing its base tensors."""
    if rank < 1 or hasattr(bank, "expert_lora"):
        raise ValueError(
            "Expected a positive rank and an unadapted GPT-OSS expert bank"
        )
    if any(p.requires_grad for p in bank.parameters()):
        raise ValueError("Freeze the GPT-OSS expert bank before attaching adapters")
    bank.expert_lora = ExpertLoRA(
        bank.hidden_size,
        bank.intermediate_size,
        bank.num_experts,
        rank,
        bank.down_proj_bias.device,
    )
    # PackedExperts' native forward already handles the adapter. Transformers'
    # reference bank stores raw Parameters, so install our adapter-aware forward.
    if hasattr(bank, "gate_up_proj") and "forward" not in vars(bank):
        from .gpt_oss_experts import eager_adapter_forward

        bank.forward = MethodType(eager_adapter_forward, bank)
