"""Loom execution with Miles' optimizer, loss and batch conventions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache, partial
from hashlib import blake2b
from typing import Any

import torch
from miles.backends.training_utils.torch_native.step_runner import StepMetrics
from torch import nn

from loom.engine import _deterministic_training
from loom.train import Trainer, training_optimizer

from .forward import miles_microbatch
from .parallel import parallelism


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

    setattr(_SelectedLogProbs, "apply", staticmethod(apply))


class PolicyRunner:
    """Adapt Miles' step iterator and scheduler to Loom's single-microbatch API."""

    def __init__(self, model: nn.Module, args: Any, device: torch.device) -> None:
        from miles.backends.fsdp_utils.lr_scheduler import get_lr_scheduler
        from miles.backends.training_utils.parallel import get_parallel_state

        backend = args.backend
        layout = parallelism(backend)
        self.cp = layout.cp
        self.run_seed = backend.seed
        self.micro_step = 0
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
        cp_group = get_parallel_state().cp.group if self.cp > 1 else None
        self.microbatch = partial(miles_microbatch, cp=self.cp)
        self.trainer = Trainer._from_prepared(runner, optimizer, context_group=cp_group)
        self.optimizer = optimizer
        self.clip_grad = backend.clip_grad
        self.lr_scheduler = get_lr_scheduler(args, optimizer)

    # Miles' batch fetches and callbacks also run in deterministic mode.
    @torch.no_grad()
    @_deterministic_training()
    def forward_only_step(
        self,
        batches: Iterable[dict],
        compute: Callable[[torch.Tensor, dict], dict],
    ) -> list[dict]:
        return [
            compute(
                self.trainer.forward(self.microbatch(self.trainer.model, batch)), batch
            )
            for batch in batches
        ]

    def zero_grad(self) -> None:
        self.trainer.zero_grad()

    @_deterministic_training()
    def forward_backward_step(
        self,
        batches: Iterable[dict],
        loss_closure: Callable[[torch.Tensor, dict], tuple[torch.Tensor, dict]],
    ) -> list[dict]:
        # Miles scales each local loss for a DP mean. Loom averages across
        # DP x CP, so sum the disjoint response slices over CP exactly once.
        def scaled(
            batch: dict, logits: torch.Tensor, _: dict
        ) -> tuple[torch.Tensor, dict]:
            loss, log = loss_closure(logits, batch)
            return (loss * self.cp if self.cp > 1 else loss), log

        logs = []
        for batch in batches:
            key = f"{self.run_seed}:{self.micro_step}".encode()
            seed = int.from_bytes(blake2b(key, digest_size=8).digest())
            microbatch = self.microbatch(self.trainer.model, batch, sr_seed=seed)
            logs.append(
                self.trainer.forward_backward(
                    microbatch, loss_fn=partial(scaled, batch)
                )
            )
            self.micro_step += 1
        return logs

    def apply_step(self, *, max_grad_norm: float | None = None) -> StepMetrics:
        metrics = self.trainer.optim_step(
            max_grad_norm=self.clip_grad if max_grad_norm is None else max_grad_norm
        )
        self.lr_scheduler.step()
        return StepMetrics(
            metrics.grad_norm,
            {
                f"lr-pg_{i}": group["lr"]
                for i, group in enumerate(self.optimizer.param_groups)
            },
        )
