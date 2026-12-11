"""Causal language model presets for the training benchmark."""

from contextlib import ExitStack
from importlib import import_module
from inspect import signature

import torch
from torch import Tensor, nn

from ..layers import attach_lora
from ..numerics import DType, ParameterNumerics
from ..parallelism import Parallelism

MODEL_NAMES = (
    "tiny-dense",
    "tiny-moe",
    "gpt-oss-tiny",
    "gpt-oss-20b",
    "deepseek-v3-tiny",
)
GPT_OSS_PRESETS = {"gpt-oss-20b", "gpt-oss-tiny"}


def resolve_lora_scope(name: str, rank: int, scope: str | None) -> str | None:
    """GPT-OSS defaults to adapting attention and experts when LoRA is enabled."""
    if name in GPT_OSS_PRESETS and rank > 0 and scope in (None, "all", "qv"):
        return scope or "all"
    if scope is not None:
        raise ValueError(
            "lora_scope must be all or qv and requires GPT-OSS with a positive LoRA rank"
        )
    return None


class BenchmarkLM(nn.Module):
    vocab_size: int
    max_seq_len: int
    lm_head: nn.Linear
    pad_token_id = 0
    ddp_find_unused_parameters = False
    lora_targets: tuple[str, ...] = ()

    def forward_hidden(self, input_ids: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(
        self, input_ids: Tensor, *, head_chunk_size: int = 0, packed=None
    ) -> Tensor:
        hidden = (
            self.forward_hidden(input_ids)
            if packed is None
            else self.forward_hidden(input_ids, packed=packed)
        )
        if head_chunk_size:
            from ..engine import chunked_target_logprobs

            return chunked_target_logprobs(
                hidden, self.lm_head, input_ids, head_chunk_size
            )
        return self.lm_head(hidden)


@torch.no_grad()
def _count_expert_rows(
    model, input_ids, routers, num_experts, *, indices_slot, packed=None
):
    """Count routed rows (including padding) by layer and expert in a separate pass."""
    counts = []

    def count(router, args, output):
        indices = output[indices_slot]
        counts.append(torch.bincount(indices.flatten(), minlength=num_experts))

    if not routers:
        raise ValueError("Expert row counts require a routed model")
    with ExitStack() as cleanup:
        for router in routers:
            cleanup.enter_context(router.register_forward_hook(count))
        if packed is None:
            model.forward_hidden(input_ids)
        else:
            model.forward_hidden(input_ids, packed=packed)
    return torch.stack(counts)


def _custom_model(
    spec: str, device: torch.device, dtype: torch.dtype, weights: str
) -> nn.Module:
    module_name, factory_name = spec.split(":", 1)
    if not module_name or not factory_name.isidentifier():
        raise ValueError(
            "Custom models use an import path such as mypackage.model:build"
        )
    factory = getattr(import_module(module_name), factory_name, None)
    if not callable(factory):
        raise ValueError(f"Model factory {spec!r} must be callable")
    kwargs = dict(device=device, dtype=dtype)
    if weights == "pretrained":
        kwargs["weights"] = weights
        try:
            signature(factory).bind(**kwargs)
        except TypeError as error:
            raise ValueError(
                f"{spec} must accept a weights keyword to load pretrained weights"
            ) from error
    model = factory(**kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"{spec} must return a torch.nn.Module")
    vocab_size = getattr(model, "vocab_size", None)
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError(f"{spec} must expose a positive integer vocab_size")
    return model


def build_model(
    name: str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | DType = torch.float32,
    lora_rank: int = 0,
    lora_scope: str | None = None,
    weights: str = "random",
    expert_weights: str | None = None,
    numerics: dict[str, ParameterNumerics | dict] | None = None,
    parallelism: Parallelism | None = None,
) -> nn.Module:
    """Build a preset or 'module:factory'. A factory receives device and dtype keywords.

    A factory returns a PyTorch module with a positive int vocab_size and forward(ids)
    producing [batch, sequence, vocab] logits. It can expose lora_targets to opt in
    to Loom's linear adapters. Only pretrained loads receive a weights keyword.
    Numerics rules use canonical parameter names. Parallelism describes the
    intended trainer layout; the trainer owns distributed initialization.
    """
    if parallelism is not None:
        parallelism.validate_runtime()
    if lora_rank < 0:
        raise ValueError("lora_rank must be nonnegative")
    if isinstance(dtype, DType):
        dtype = dtype.as_torch()
    lora_scope = resolve_lora_scope(name, lora_rank, lora_scope)
    if weights not in ("random", "pretrained"):
        raise ValueError("weights must be random or pretrained")
    if expert_weights is not None and (
        name != "gpt-oss-20b"
        or weights != "pretrained"
        or expert_weights not in {"mxfp4", "bf16"}
    ):
        raise ValueError(
            "expert_weights selects mxfp4 or bf16 for pretrained gpt-oss-20b"
        )
    if expert_weights == "mxfp4" and not lora_rank:
        raise ValueError("packed MXFP4 experts require LoRA with frozen expert weights")
    device = torch.device(device)
    if ":" in name:
        model = _custom_model(name, device, dtype, weights)
    elif name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model {name!r}. Use module:factory or a preset from {MODEL_NAMES}"
        )
    elif weights == "pretrained" and name != "gpt-oss-20b":
        raise ValueError("Pretrained preset weights are only available for gpt-oss-20b")
    elif name in ("tiny-dense", "tiny-moe"):
        from .tiny import TinyLM

        with torch.device(device):
            model = TinyLM(routed=name == "tiny-moe").to(dtype=dtype)
    elif name in GPT_OSS_PRESETS:
        from .gpt_oss import build_gpt_oss

        model = build_gpt_oss(
            name, device, dtype, weights, expert_weights=expert_weights
        )
    else:
        from .deepseek_v3 import build_deepseek_v3

        model = build_deepseek_v3(device, dtype, lora_rank)
    if lora_scope:
        from .gpt_oss import attach_gpt_oss_lora

        attach_gpt_oss_lora(model, lora_rank, lora_scope)
    elif lora_rank:
        attach_lora(model, lora_rank)
    if numerics is not None:
        from ..parameter_policy import configure_parameter_numerics

        configure_parameter_numerics(model, numerics, parallelism=parallelism)
    return model.train()
