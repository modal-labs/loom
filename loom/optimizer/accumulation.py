"""Stochastically rounded BF16 gradient buffers for full fine-tuning."""

from __future__ import annotations

from functools import partial
from weakref import ref

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from ..kernels.bf16_grad import accumulate_bf16
from ..kernels.rounding import RoundingKey, RoundingStream, model_rounding_key


def full_fine_tuning(model: nn.Module) -> bool:
    """Custom modules can contain LoRA factors without declaring slots at the root."""
    return not any(getattr(m, "num_adapters", 0) for m in model.modules())


def _accumulate(
    owner: ref[nn.Parameter], key: RoundingKey, incoming: tuple[Tensor, ...]
) -> tuple[Tensor, ...]:
    p = owner()
    if p is None or p.grad is None:
        return incoming
    (grad,) = incoming
    # Clear .grad so AccumulateGrad adopts the sum without adding twice.
    result = accumulate_bf16(
        grad, p.grad, key.draws(p.numel(), RoundingStream.BF16_GRAD)
    )
    p.grad = None
    return (result,)


def configure_gradient_accumulation(
    model: nn.Module,
    ignored: set[nn.Parameter] | None = None,
    replicas: dist.ProcessGroup | None = None,
) -> None:
    """Configure after EP placement and before FSDP replaces the parameters."""
    if hasattr(model, "_gradient_accumulators"):
        return
    bf16 = {
        name: p
        for name, p in model.named_parameters()
        if p.requires_grad and p.dtype == torch.bfloat16
    }
    if not bf16:
        return
    key = model_rounding_key(model)
    if replicas is not None:
        setattr(model, "_sr_replicas", (replicas, RoundingKey(0, key.device)))
    nodes = []
    for name, p in bf16.items():
        if ignored is not None and p not in ignored:
            # Let the post-accumulation hook see the FP32 reduced shard before
            # the usual FSDP cast. Its persistent .grad will be BF16.
            p.grad_dtype = None
        else:
            # Hook AccumulateGrad itself so autograd.grad (e.g. chunked
            # head recomputation) cannot consume the running gradient.
            node = torch.autograd.graph.get_gradient_edge(p).node
            node.register_prehook(partial(_accumulate, ref(p), key.site(name)))
            nodes.append(node)
    # PyTorch keeps only weak references to the accumulator nodes.
    setattr(model, "_gradient_accumulators", nodes)


class _ShardAccumulator:
    """Move the previous shard aside only when this leaf participates."""

    def __init__(self, param: Tensor, key: RoundingKey) -> None:
        self.param = ref(param)
        self.key = key
        self.previous: DTensor | None = None

    def before_reduce(self, _: Tensor) -> None:
        p = self.param()
        assert p is not None
        if p.grad is not None:
            assert isinstance(p.grad, DTensor)
            self.previous = p.grad
            p.grad = None

    def after_reduce(self, p: Tensor) -> None:
        grad = p.grad
        assert isinstance(grad, DTensor)
        incoming = grad.to_local()
        previous, self.previous = self.previous, None
        old = previous.to_local() if previous is not None else None
        result = accumulate_bf16(
            incoming, old, self.key.draws(incoming.numel(), RoundingStream.BF16_GRAD)
        )
        p.grad = (
            previous
            if result is old
            else DTensor.from_local(
                result,
                grad.device_mesh,
                grad.placements,
                shape=grad.shape,
                stride=grad.stride(),
            )
        )


def install_fsdp_accumulation(model: nn.Module) -> None:
    if not hasattr(model, "_gradient_accumulators"):
        return
    shared = getattr(model, "_sr_replicas", None)
    key = shared[1] if shared is not None else model_rounding_key(model)
    names = {p: name for name, p in model.named_parameters()}

    def install(module: nn.Module) -> None:
        # FSDP creates the unsharded leaf lazily on the first all-gather.
        def after_unshard(module: nn.Module, _args: tuple) -> None:
            assert isinstance(module, FSDPModule)
            for group in module._get_fsdp_state()._fsdp_param_groups:
                for param in group.fsdp_params:
                    p = param.sharded_param
                    if p.requires_grad and p.dtype == torch.bfloat16:
                        site = key.site(names[p])
                        accumulator = _ShardAccumulator(p, site)
                        param.unsharded_param.register_post_accumulate_grad_hook(
                            accumulator.before_reduce
                        )
                        p.register_post_accumulate_grad_hook(accumulator.after_reduce)
            handle.remove()

        handle = module.register_forward_pre_hook(after_unshard)

    for module in model.modules():
        if isinstance(module, FSDPModule):
            install(module)
