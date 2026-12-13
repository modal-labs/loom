"""Register Loom on the Miles driver, leaving its native trainer selections intact."""

from __future__ import annotations

import argparse
from functools import wraps
from typing import Any

_ACTOR = "loom_miles.actor.LoomTrainRayActor"


def _validate_lora(args: argparse.Namespace) -> None:
    """Resolve the same HF targets that the rollout engine receives."""
    from miles.utils.lora.arguments import _resolve_lora_targets, load_hf_config
    from miles.utils.lora.utils import targets_expert_leaves

    if args.multi_lora_n_adapters:
        raise ValueError(
            "Loom's Miles actor supports a single adapter per training job"
        )
    if args.lora_adapter_path or args.lora_adapter_convert_save:
        raise ValueError("Use --load to resume a Loom training checkpoint")
    if args.lora_rank < 0:
        raise ValueError("--lora-rank must be nonnegative")
    args.multi_lora = False
    args.lora_type = args.lora_type or "canonical_lora"
    if not args.lora_rank:
        return
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank
    if (
        args.lora_alpha != args.lora_rank
        or args.lora_type != "canonical_lora"
        or args.lora_dropout
    ):
        raise ValueError(
            "Loom requires canonical_lora, alpha equal to rank and zero dropout"
        )
    if args.lora_train_only or args.check_weight_update_equal:
        raise ValueError("Loom LoRA requires adapter-only weight updates")
    args.hf_lora_targets = _resolve_lora_targets(
        args, load_hf_config(args.hf_checkpoint)
    )
    args.lora_adapter_targets = list(args.hf_lora_targets)
    if (
        targets_expert_leaves(args.hf_lora_targets)
        and not args.experts_shared_outer_loras
    ):
        raise ValueError("Expert LoRA requires --experts-shared-outer-loras")
    if args.experts_shared_outer_loras:
        args.sglang_experts_shared_outer_loras = True


def _validate_config(config: Any) -> None:
    """Check resolved options, including the offload defaults chosen by Miles."""
    backend = config.backend
    if not backend.global_batch_size:
        raise ValueError(
            "The Miles learning rate schedule requires --global-batch-size"
        )
    if backend.save and (backend.async_save or backend.no_save_optim):
        raise ValueError("Loom uses synchronous Miles checkpoints with optimizer state")
    if config.offload_train or backend.optimizer_cpu_offload:
        raise ValueError("Loom requires GPU-resident training state")
    if (
        config.lora_rank
        and config.colocate
        and config.offload_rollout
        and not config.lora_base_cpu_backup
    ):
        raise ValueError(
            "Colocated LoRA rollout offload requires --lora-base-cpu-backup"
        )
    if (
        backend.optimizer != "adam"
        or backend.fp16
        or backend.kernel_backend != "native"
    ):
        raise ValueError("Loom requires AdamW, BF16 and native kernels")
    if not config.lora_rank and backend.keep_fp32_master:
        raise ValueError(
            "Set --lora-rank for FP32 adapters or --no-keep-fp32-master for full BF16 training"
        )
    if (
        config.true_on_policy_mode
        or config.use_routing_replay
        or config.use_rollout_routing_replay
    ):
        raise ValueError(
            "Loom does not implement Miles routing replay or true-on-policy mode"
        )
    if config.use_critic or config.ref_update_interval:
        raise ValueError(
            "Loom supports a policy actor with an optional fixed reference"
        )


def patch_miles() -> None:
    """Add --train-backend loom to Miles' Python and Ray entrypoints, once per driver."""
    from miles.ray.specs.train import TrainerSpec
    from miles.utils import arguments

    if getattr(TrainerSpec, "_loom_patched", False):
        return

    # Both Miles' preliminary parser and its full parser use this provider.
    # Keep the public selection distinct until the backend-specific args are built.
    add_arguments = arguments.AllConfig.add_arguments
    detect = arguments.parse_args_train_backend
    validate = arguments.validate_lora_args
    create = TrainerSpec.create

    def add_backend(parser: argparse.ArgumentParser) -> None:
        add_arguments(parser=parser)
        backend = parser._option_string_actions["--train-backend"]
        backend.choices = (*backend.choices, "loom")

    @wraps(detect)
    def detect_backend() -> str:
        selected = detect()
        # Use Miles' typed FSDP options, including LR scheduling and checkpoint flags.
        return "fsdp" if selected == "loom" else selected

    @wraps(validate)
    def validate_backend(args: argparse.Namespace) -> None:
        if args.train_backend != "loom":
            return validate(args)
        if args.cluster_backend != "ray":
            raise ValueError("Loom requires the Miles Ray launcher")
        _validate_lora(args)
        args.train_backend = "fsdp"
        args.train_env_vars = {**args.train_env_vars, "LOOM_MILES_BACKEND": "1"}

    def create_spec(cls: type, config: Any) -> Any:
        spec = create(config)
        if (
            config.train_backend == "fsdp"
            and config.train_env_vars.get("LOOM_MILES_BACKEND") == "1"
        ):
            _validate_config(config)
            # Ray imports this path in another process. No worker-local registry patch.
            return spec.model_copy(update={"worker_class": _ACTOR})
        return spec

    arguments.AllConfig.add_arguments = staticmethod(add_backend)
    arguments.parse_args_train_backend = detect_backend
    arguments.validate_lora_args = validate_backend
    TrainerSpec.create = classmethod(create_spec)
    TrainerSpec._loom_patched = True
