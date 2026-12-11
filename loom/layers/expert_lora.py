"""GPT-OSS routed expert LoRA with hidden-side factors shared across experts."""

from contextlib import nullcontext
from math import sqrt
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.grouped_linear import grouped_linear
from ..tracing import adapter_range


class ExpertLoRA(nn.Module):
    """Six ordinary FP32 factors. A maps in -> rank and B maps rank -> out."""

    def __init__(self, hidden, intermediate, experts, rank, device):
        super().__init__()
        self.rank = self.lora_alpha = rank
        self.compute_dtypes: dict[str, torch.dtype] = {}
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
        overrides = self.compute_dtypes
        with (
            adapter_range("expert_gate_up"),
            torch.autocast(states.device.type, enabled=False)
            if overrides
            else nullcontext(),
        ):
            # Compute both shared A factors before top-k expansion. Matching
            # dtypes can share a single GEMM and dispatch.
            ga = overrides.get("gate_A", states.dtype)
            ua = overrides.get("up_A", states.dtype)
            if ga == ua:
                outer = torch.cat((self.gate_A, self.up_A)).to(ga)
                reduced = F.linear(states.to(ga), outer).index_select(0, token_ids)
                gate, up = reduced.split(self.rank, dim=1)
            else:
                gate = F.linear(states.to(ga), self.gate_A.to(ga)).index_select(
                    0, token_ids
                )
                up = F.linear(states.to(ua), self.up_A.to(ua)).index_select(
                    0, token_ids
                )
            if overrides:
                gate = gate.to(overrides.get("gate_B", states.dtype))
                up = up.to(overrides.get("up_B", states.dtype))
            gate = grouped_linear(gate, self.gate_B, ends)
            up = grouped_linear(up, self.up_B, ends)
            if overrides:
                return gate.to(states.dtype), up.to(states.dtype)
            return gate, up

    def down(self, activated, ends):
        overrides = self.compute_dtypes
        with (
            adapter_range("expert_down"),
            torch.autocast(activated.device.type, enabled=False)
            if overrides
            else nullcontext(),
        ):
            a_dtype = overrides.get("down_A", activated.dtype)
            b_dtype = overrides.get("down_B", activated.dtype)
            reduced = grouped_linear(activated.to(a_dtype), self.down_A, ends)
            if overrides:
                reduced = reduced.to(b_dtype)
            delta = F.linear(reduced, self.down_B.to(b_dtype))
            return delta.to(activated.dtype) if overrides else delta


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
