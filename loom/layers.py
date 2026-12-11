"""PyTorch layers that model factories can compose independently."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tracing import adapter_range


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        shape = (batch, length, self.heads, width // self.heads)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, width))


def feed_forward(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, 2 * width, bias=False),
        nn.GELU(),
        nn.Linear(2 * width, width, bias=False),
    )


class TopKRouter(nn.Module):
    def __init__(self, width: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(width, num_experts, bias=False)

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        logits, indices = self.gate(rows).topk(self.top_k, dim=-1)
        return logits.float().softmax(dim=-1).to(rows.dtype), indices


class RoutedMLP(nn.Module):
    def __init__(self, width: int, num_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(width, num_experts=num_experts, top_k=top_k)
        self.experts = nn.ModuleList(
            feed_forward(width) for _ in range(self.router.num_experts)
        )

    def forward(self, x: Tensor) -> Tensor:
        rows = x.flatten(0, 1)
        weights, indices = self.router(rows)
        output = torch.zeros_like(rows)
        # Empty experts receive zero rows, so all parameters participate in DDP backward.
        for number, expert in enumerate(self.experts):
            tokens, slots = torch.where(indices == number)
            values = expert(rows[tokens]) * weights[tokens, slots, None]
            output.index_add_(0, tokens, values)
        return output.view_as(x)


class LoRALinear(nn.Module):
    """A linear projection plus a unit-scaled FP32 adapter. attach_lora freezes the base."""

    def __init__(self, base: nn.Linear, rank: int, *, projection: str = "linear"):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        if (
            type(base) is not nn.Linear
            or "forward" in vars(base)
            or any(
                (
                    base._forward_hooks,
                    base._forward_pre_hooks,
                    base._backward_hooks,
                    base._backward_pre_hooks,
                )
            )
        ):
            raise ValueError(
                "LoRA requires a plain nn.Linear without custom forward or hooks"
            )
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.register_parameter("bias", base.bias)
        self.lora_alpha = rank
        self.projection = projection
        options = {"bias": False, "dtype": torch.float32, "device": base.weight.device}
        self.lora_A = nn.Linear(base.in_features, rank, **options)
        self.lora_B = nn.Linear(rank, base.out_features, **options)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: Tensor) -> Tensor:
        with adapter_range(f"{self.projection}.A"):
            reduced = F.linear(x, self.lora_A.weight.to(x.dtype))
        with adapter_range(f"{self.projection}.B"):
            update = F.linear(reduced, self.lora_B.weight.to(x.dtype))
        return F.linear(x, self.weight, self.bias) + update


def attach_lora(model: nn.Module, rank: int) -> None:
    """Freeze the model and attach trainable adapters to its named linear targets."""
    targets = getattr(model, "lora_targets", ())
    if not targets:
        raise ValueError("Set lora_targets on the model to use a positive LoRA rank")
    layers = {
        path: module
        for path, module in model.named_modules()
        if path and path.rsplit(".", 1)[-1] in targets
    }
    missing = set(targets) - {path.rsplit(".", 1)[-1] for path in layers}
    if missing:
        raise ValueError(f"LoRA targets did not match linear layers: {sorted(missing)}")
    replacements = {
        path: LoRALinear(base, rank, projection=path.rsplit(".", 1)[-1])
        for path, base in layers.items()
    }
    model.requires_grad_(False)
    for path, adapter in replacements.items():
        model.set_submodule(path, adapter)
