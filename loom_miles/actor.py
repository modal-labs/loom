"""Miles Ray worker for the Loom trainer. Imported directly by worker class path."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.torch_native.step_runner import LinearStepRunner
from miles.backends.training_utils.torch_native.step_runner import (
    StepRunner as MilesStepRunner,
)
from miles.utils.context_utils import with_defer
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

from loom.engine import _deterministic_training
from loom.train import Trainer, _warmup_moe_graphs

from . import checkpoint, inkling2, qwen
from .forward import miles_forward
from .model import build_model, policy_tflops
from .parallel import initialize_parallelism, parallelism
from .runner import PolicyRunner, enable_loom_scoring
from .weights import build_weight_updater


class ReferenceRunner(LinearStepRunner):
    """Score the frozen reference in the policy's deterministic mode."""

    @torch.no_grad()
    @_deterministic_training()
    def forward_only_step(
        self,
        batches: Iterable[dict],
        compute: Callable[[torch.Tensor, dict], dict],
    ) -> list[dict]:
        return super().forward_only_step(batches, compute)


class LoomTrainRayActor(TorchNativeTrainRayActor):
    backend_name = "loom"

    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int:
        if role != "actor" or with_opd_teacher or ckpt_load_config is not None:
            raise ValueError("Loom supports the Miles torch-native policy actor")
        if (
            recv_ckpt_src_rank is not None
            or indep_dp_info.quorum_id
            or indep_dp_store_addr
        ):
            raise ValueError("Independent DP recovery is unsupported by Loom")
        inkling2.register_configs()
        qwen.register_config()
        self._init_common(args, role, with_ref)
        experts = initialize_parallelism(parallelism(args.backend))
        if args.debug_rollout_only:
            return 0
        if args.loss_type == "score_centering":
            enable_loom_scoring()
        if dist.get_rank() == 0:
            init_tracking(args, primary=False)
        if args.start_rollout_id is None:
            args.start_rollout_id = 0
        self.prof = TrainProfiler(args)
        if options := qwen.tokenizer_options(args.hf_checkpoint):
            from miles.utils.distributed_utils import one_rank_at_a_time
            from miles.utils.hf_utils.config import load_hf_config
            from transformers import AutoTokenizer

            # Miles repairs tokenizer components from the root tokenizer.json.
            # Qwen4 keeps the compatible vocabulary in a separate subfolder.
            with one_rank_at_a_time():
                self.hf_config = load_hf_config(args.hf_checkpoint)
                self.tokenizer: Any = AutoTokenizer.from_pretrained(
                    args.hf_checkpoint, **options
                )
                if args.chat_template_path:
                    self.tokenizer.chat_template = Path(
                        args.chat_template_path
                    ).read_text()
            self.token_space_processor = None
        else:
            self.load_hf_assets()
        if self.hf_config.model_type in inkling2.PRESET_BY_TYPE:
            # The Small tokenizer lacks aliases for these existing vocabulary entries.
            self.tokenizer.pad_token = "<|endoftext|>"
            self.tokenizer.eos_token = "<|content_model_end_sampling|>"
        if not args.lora_rank and getattr(self.hf_config, "quantization_config", None):
            raise ValueError("Quantized rollout weights require --lora-rank")
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(args.backend.seed)
        self.model = build_model(args, device, expert_parallel=experts)
        self.runner = PolicyRunner(self.model, args, device)
        self.model_parts = [self.model]
        self.optimizer = self.runner.optimizer
        self.optimizers = [self.optimizer]
        self.lr_scheduler = self.runner.lr_scheduler
        self.global_step = self.micro_step = 0
        self.max_tokens_per_gpu = args.max_tokens_per_gpu

        if with_ref:
            reference = build_model(
                args, device, reference=True, expert_parallel=experts
            )
            scorer = Trainer._from_prepared(
                reference, None, context_group=self.runner.trainer.context_group
            )
            self.ref_runner = ReferenceRunner(
                partial(miles_forward, scorer, cp=self.runner.cp)
            )
        self.weight_updater = build_weight_updater(args, self.model, self.hf_config)
        checkpoint.load(self)
        _warmup_moe_graphs(self.model)
        self._restore_published_weight_version(int(args.start_rollout_id))
        self.prof.on_init_end()
        return int(args.start_rollout_id)

    @property
    def _fwd_tflops(self) -> Callable[[list[int]], float]:
        return partial(policy_tflops, self.model, self._world_size, forward_only=True)

    @property
    def _train_tflops(self) -> Callable[[list[int]], float]:
        return partial(policy_tflops, self.model, self._world_size)

    def _step_runner(self) -> MilesStepRunner:
        return self.runner

    def _log_probs(
        self,
        runner: MilesStepRunner,
        data_iterator: DataIterator,
        num_microbatches: list[int],
        store_prefix: str = "",
    ) -> dict[str, list[torch.Tensor]]:
        # The training forward scores the same weights. Miles reuses its log-probs.
        if store_prefix or not self.args.skip_actor_forward_only:
            return super()._log_probs(
                runner, data_iterator, num_microbatches, store_prefix
            )
        if (
            len(num_microbatches) != 1
            or data_iterator.rollout_data.get("log_probs") is not None
        ):
            raise ValueError(
                "--skip-actor-forward-only requires one optimizer step per rollout "
                "and rollout data without actor log-probs"
            )
        return {}

    def _optimizer_steps(
        self,
        runner: MilesStepRunner,
        data_iterator: DataIterator,
        num_microbatches: list[int],
        rollout_id: int,
    ) -> None:
        # Start from the checkpointed position, discarding any compile warmup.
        self.runner.micro_step = self.micro_step
        super()._optimizer_steps(runner, data_iterator, num_microbatches, rollout_id)
        self.global_step += len(num_microbatches)
        self.micro_step = self.runner.micro_step

    def _save_checkpoint(self, rollout_id: int) -> None:
        checkpoint.save(self, rollout_id)
