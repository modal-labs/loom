"""Miles Ray worker for the Loom trainer. Imported directly by worker class path."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.distributed as dist
from miles.backends.fsdp_utils import checkpoint
from miles.backends.fsdp_utils.parallel import create_fsdp_parallel_state
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.parallel import set_parallel_state
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.utils.context_utils import with_defer
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

from loom.engine import StepRunner

from .forward import miles_forward
from .model import build_model
from .runner import PolicyRunner, enable_loom_scoring
from .weights import LoomWeightIterator


def _rounding_path(root: str, iteration: int) -> Path:
    directory = Path(root).expanduser() / f"iter_{iteration:07d}"
    return directory / f"loom_rounding_{dist.get_rank()}.json"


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
        self._init_common(args, role, with_ref)
        set_parallel_state(create_fsdp_parallel_state(args))
        if args.debug_rollout_only:
            return 0
        if args.loss_type == "score_centering":
            enable_loom_scoring()
        if dist.get_rank() == 0:
            init_tracking(args, primary=False)
        if args.start_rollout_id is None:
            args.start_rollout_id = 0
        self.prof = TrainProfiler(args)
        self.load_hf_assets()
        if not args.lora_rank and getattr(self.hf_config, "quantization_config", None):
            raise ValueError("Quantized GPT-OSS rollout weights require --lora-rank")
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(args.backend.seed)
        self.model = build_model(args, device)
        self.runner = PolicyRunner(self.model, args, device)
        self.model_parts = [self.model]
        self.optimizer = self.runner.optimizer
        self.optimizers = [self.optimizer]
        self.lr_scheduler = self.runner.lr_scheduler
        self.global_step = self.micro_step = 0
        self.max_tokens_per_gpu = args.max_tokens_per_gpu

        if with_ref:
            reference = build_model(args, device, reference=True)
            self.ref_runner = StepRunner(reference, None, forward_fn=miles_forward)
        self.weight_updater = self._build_weight_updater(
            self.model, LoomWeightIterator.build
        )
        payload = checkpoint.load(self)
        if args.backend.load and payload is None:
            raise RuntimeError(
                f"Could not restore Miles checkpoint from {args.backend.load}"
            )
        rng = self.model.rounding_rng
        if payload and rng is not None and not args.backend.no_load_rng:
            if payload["metadata"]["world_size"] != dist.get_world_size():
                raise ValueError(
                    "Resuming stochastic rounding requires the saved world size"
                )
            path = _rounding_path(args.backend.load, payload["iteration"])
            rng.load_state_dict(json.loads(path.read_text()))
        checkpoint.finalize_load(self, payload)
        self._restore_published_weight_version(int(args.start_rollout_id))
        self.prof.on_init_end()
        return int(args.start_rollout_id)

    def _step_runner(self) -> StepRunner:
        return self.runner

    def _optimizer_steps(
        self,
        runner: StepRunner,
        data_iterator: DataIterator,
        num_microbatches: list[int],
        rollout_id: int,
    ) -> None:
        super()._optimizer_steps(runner, data_iterator, num_microbatches, rollout_id)
        # Miles persists these counters, but the torch-native loop only logs
        # rollout-local step indices. Exclude forward-only and compile passes.
        self.global_step += len(num_microbatches)
        self.micro_step += sum(num_microbatches)

    def _save_checkpoint(self, rollout_id: int) -> None:
        # Miles saves Torch's global RNG. Persist the separate per-rank Philox
        # cursor before Miles publishes this iteration in its checkpoint tracker.
        if (rng := self.model.rounding_rng) is not None:
            path = _rounding_path(self.args.backend.save, rollout_id + 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rng.state_dict()))
        checkpoint.save(self, rollout_id)
