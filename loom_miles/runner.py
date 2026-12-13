"""Loom execution with Miles' optimizer, loss and batch conventions."""

from __future__ import annotations

from functools import cache
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from loom.engine import StepMetrics, StepRunner
from loom.parallelism import Parallelism
from loom.train import training_optimizer

from .forward import miles_forward


@cache
def enable_loom_scoring() -> None:
    """Use Loom for the dense score-centering case in this Ray worker."""
    from miles.backends.training_utils.loss.hub.score_centering.selected_log_probs import (
        _SelectedLogProbs,
    )

    from loom.kernels.logprobs import logprobs_extract

    # Miles handles ID validation, chunking, temperature, and restricted
    # sampling support before calling this autograd function.
    original = _SelectedLogProbs.apply

    def apply(
        logits: torch.Tensor,
        ids: torch.Tensor,
        group: torch.distributed.ProcessGroup | None,
        vocab_size: int,
        with_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not with_entropy
            and group is None
            and vocab_size == logits.size(1)
            and logits.is_cuda
            and logits.dtype == torch.float32
        ):
            selected = logprobs_extract(logits, ids.masked_fill(ids == -1, -100))
            return selected, logits.new_zeros(logits.size(0))
        return original(logits, ids, group, vocab_size, with_entropy)

    _SelectedLogProbs.apply = staticmethod(apply)


class PolicyRunner(StepRunner):
    """One CP1 policy. Miles controls step boundaries and loss normalization."""

    def __init__(self, model: nn.Module, args: Any, device: torch.device) -> None:
        backend = args.backend
        layout = Parallelism(
            num_gpus=backend.world_size,
            fsdp=backend.world_size // backend.dp_replicate_size,
        )
        runner, optimizer = training_optimizer(
            model,
            device,
            backend.lr,
            broadcast_buffers=False,
            parallelism=layout,
        )
        for group in optimizer.param_groups:
            group.update(
                betas=(backend.adam_beta1, backend.adam_beta2),
                eps=backend.adam_eps,
                weight_decay=backend.weight_decay,
            )
        super().__init__(runner, optimizer, forward_fn=miles_forward)
        self.clip_grad = backend.clip_grad
        from miles.backends.fsdp_utils.lr_scheduler import get_lr_scheduler

        self.lr_scheduler = get_lr_scheduler(args, optimizer)

    def apply_step(self) -> StepMetrics:
        # All trainable parameters are either replicated or FSDP DTensors.
        # clip_grad_norm_ returns the pre-clip norm, including every shard.
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.clip_grad if self.clip_grad > 0 else float("inf"),
        )
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        self.optimizer.step()
        self.lr_scheduler.step()
        return StepMetrics(
            float(norm),
            {
                f"lr-pg_{i}": group["lr"]
                for i, group in enumerate(self.optimizer.param_groups)
            },
        )
