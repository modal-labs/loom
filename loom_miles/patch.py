"""Register Loom on the Miles driver, leaving its native trainer selections intact."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from functools import wraps
from typing import Any

_ACTOR = "loom_miles.actor.LoomTrainRayActor"
_ArgsProvider = Callable[[argparse.ArgumentParser], argparse.ArgumentParser]


def _validate_lora(args: argparse.Namespace) -> None:
    """Resolve the same HF targets that the rollout engine receives."""
    from miles.utils.lora.arguments import _resolve_lora_targets, load_hf_config
    from miles.utils.lora.utils import targets_expert_leaves

    from . import inkling2, qwen, routed

    slots = args.multi_lora_n_adapters
    if slots < 0 or (slots and not args.lora_rank):
        raise ValueError(
            "--multi-lora-n-adapters requires a nonnegative count and --lora-rank"
        )
    if args.lora_adapter_path or args.lora_adapter_convert_save:
        raise ValueError("Use --load to resume a Loom training checkpoint")
    if args.lora_rank < 0:
        raise ValueError("--lora-rank must be nonnegative")
    # Miles' multi_lora flag selects Tinker, disabling live weight updates
    # and ordinary RL loss normalization. Loom uses its slot count directly.
    args.multi_lora = False
    if slots > 1:
        if args.update_weight_transfer_mode == "http-lora":
            raise ValueError("http-lora supports a single rollout adapter")
        if args.allgather_cp:
            raise ValueError(
                "Miles adapter slots require zigzag CP. Remove --allgather-cp"
            )
        if not args.custom_generate_function_path:
            args.custom_generate_function_path = "loom_miles.rollout.generate"
        if not args.custom_convert_samples_to_train_data_path:
            args.custom_convert_samples_to_train_data_path = (
                "loom_miles.rollout.convert_samples_to_train_data"
            )
    args.lora_type = args.lora_type or "canonical_lora"
    if not args.lora_rank:
        return
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank
    if args.lora_alpha <= 0 or args.lora_type != "canonical_lora" or args.lora_dropout:
        raise ValueError(
            "Loom requires canonical_lora, positive alpha and zero dropout"
        )
    if args.lora_train_only or args.check_weight_update_equal:
        raise ValueError("Loom LoRA requires adapter-only weight updates")
    config = load_hf_config(args.hf_checkpoint)
    if config.model_type in inkling2.PRESET_BY_TYPE:
        from miles.utils.lora.hf_lora_targets import parse_lora_targets

        args.hf_lora_targets = inkling2.resolve_targets(
            parse_lora_targets(args.target_modules),
            parse_lora_targets(args.exclude_modules),
        )
    elif config.model_type in qwen.FAMILIES:
        args.hf_lora_targets = qwen.resolve_targets(args, config)
    elif config.model_type in routed.PRESET_BY_TYPE:
        args.hf_lora_targets = routed.resolve_targets(args, config)
    else:
        args.hf_lora_targets = _resolve_lora_targets(args, config)
    if config.model_type in qwen.FAMILIES:
        from miles.utils.lora.hf_lora_targets import gdn_in_proj_served_targets

        args.lora_adapter_targets = gdn_in_proj_served_targets(
            args.hf_lora_targets, args.hf_lora_targets
        )
    else:
        args.lora_adapter_targets = list(args.hf_lora_targets)
    if config.model_type in {
        "gpt_oss",
        "qwen3_5_moe",
        "qwen4_moe",
    } and targets_expert_leaves(args.hf_lora_targets):
        if not args.experts_shared_outer_loras and getattr(
            args, "sglang_experts_shared_outer_loras", False
        ):
            raise ValueError("Loom and SGLang must use the same expert LoRA layout")
        args.sglang_experts_shared_outer_loras = args.experts_shared_outer_loras


# Megatron options read by Miles' skip check. Loom models enable none of them.
_MEGATRON_FORWARD_OPTIONS = {
    "hidden_dropout": 0.0,
    "attention_dropout": 0.0,
    "moe_input_jitter_eps": None,
    "moe_router_force_load_balancing": False,
    "moe_router_force_biased": None,
    "moe_router_load_balancing_type": "",
}


def _scoring_pass_blockers(
    args: argparse.Namespace, megatron: Callable[[argparse.Namespace], list[str]]
) -> list[str]:
    view = argparse.Namespace(
        **{**_MEGATRON_FORWARD_OPTIONS, **vars(args), "train_backend": "megatron"}
    )
    try:
        return megatron(view)
    except AttributeError as missing:
        # Miles reads an option Loom has not classified. Keep the pass.
        return [f"--skip-actor-forward-only could not be checked for Loom: {missing}"]


def _validate_config(config: Any) -> None:
    """Check resolved options, including the offload defaults chosen by Miles."""
    from .parallel import parallelism

    backend = config.backend
    layout = parallelism(backend)
    if layout.cp > 1:
        if config.allgather_cp:
            raise ValueError("Loom CP requires zigzag slicing. Remove --allgather-cp")
        # Each zigzag shard holds two equal chunks, including any alignment tail.
        pad = config.data_pad_size_multiplier
        if pad != 1 and (pad < 2 or pad % 2):
            raise ValueError(
                "Loom CP requires --data-pad-size-multiplier 1 or a positive even number"
            )
    if backend.global_batch_size is None or backend.global_batch_size < 1:
        raise ValueError(
            "The Miles learning rate schedule requires a positive --global-batch-size"
        )
    if not config.use_dynamic_global_batch_size:
        micro = 1 if config.use_dynamic_batch_size else backend.micro_batch_size
        if micro < 1 or backend.global_batch_size % (layout.dp * micro):
            raise ValueError(
                f"--global-batch-size must be divisible by DP ({layout.dp}) "
                "times the fixed --micro-batch-size, or by DP for dynamic batches"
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
    from miles.backends.fsdp_utils import arguments as fsdp_args
    from miles.ray.specs.train import TrainerSpec
    from miles.utils import arguments

    if getattr(TrainerSpec, "_loom_patched", False):
        return

    # Both Miles' preliminary parser and its full parser use this provider.
    # Keep the public selection distinct until the backend-specific args are built.
    add_arguments = arguments.AllConfig.add_arguments
    detect = arguments.parse_args_train_backend
    load = fsdp_args.load_fsdp_args
    validate = arguments.validate_lora_args
    parse_sglang = arguments.SglangConfig.parse_args
    blockers = arguments._compute_skip_actor_forward_only_blockers
    create = TrainerSpec.create

    # Miles' preliminary parser consumes --help before backend flags are added.
    # Defer Loom's help to the full parser, leaving native backend discovery intact.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--train-backend")

    def loom_selected() -> bool:
        return selector.parse_known_args()[0].train_backend == "loom"

    def add_backend(parser: argparse.ArgumentParser) -> None:
        add_arguments(parser=parser)
        backend = parser._option_string_actions["--train-backend"]
        if backend.choices is not None:
            backend.choices = (*backend.choices, "loom")

    @wraps(detect)
    def detect_backend() -> str:
        # Use Miles' typed FSDP options, including LR scheduling and checkpoint flags.
        return "fsdp" if loom_selected() else detect()

    @wraps(load)
    def load_backend(
        extra_args_provider: _ArgsProvider | None = None,
    ) -> argparse.Namespace:
        if extra_args_provider is None or not loom_selected():
            return load(extra_args_provider)
        from loom.cli import add_moe_graph_argument

        from . import inkling2, qwen

        inkling2.register_configs()
        qwen.register_config()
        # Register EP before Miles captures which fields belong to config.backend.
        parser = fsdp_args.build_fsdp_parser()
        parser.prog = "Loom training (Miles)"
        add_moe_graph_argument(parser)
        cp = parser._option_string_actions["--context-parallel-size"]
        cp.help = (
            "Ranks sharing each document via zigzag context parallelism (default 1)."
        )
        parser.add_argument(
            "--expert-model-parallel-size",
            type=int,
            default=1,
            help="Ranks sharing each expert bank (default 1).",
        )
        args = fsdp_args.load_args_from_parser(extra_args_provider(parser))
        # Miles checks native FSDP's CP=1 before it dispatches backend validation.
        # Restore Loom's degree below, before constructing the typed config.
        args._loom_cp, args.context_parallel_size = args.context_parallel_size, 1
        return args

    @wraps(validate)
    def validate_backend(args: argparse.Namespace) -> None:
        if args.train_backend != "loom":
            return validate(args)
        args.context_parallel_size = vars(args).pop("_loom_cp")
        if args.cluster_backend != "ray":
            raise ValueError("Loom requires the Miles Ray launcher")
        _validate_lora(args)
        args.train_backend = "fsdp"
        env = {**args.train_env_vars, "LOOM_MILES_BACKEND": "1"}
        if args.expert_model_parallel_size > 1:
            # Peer EP uses NCCL symmetric memory, which Miles' cuMem default disables.
            env.setdefault(
                "NCCL_CUMEM_ENABLE", os.environ.get("NCCL_CUMEM_ENABLE", "1")
            )
        args.train_env_vars = env

    def rollout_config(cls: type, args: argparse.Namespace) -> tuple[Any, Any]:
        config, scaling = parse_sglang(args)
        env = getattr(args, "train_env_vars", None) or {}
        if env.get("LOOM_MILES_BACKEND") == "1" and args.multi_lora_n_adapters > 1:
            # Miles hardcodes one live adapter unless a server group overrides
            # it. Attention DP pins all adapters and needs one unpinned slot.
            for model in config.models:
                if model.update_weights:
                    for group in model.server_groups:
                        pinned = config.get_value("attn_dp_size", group) > 1
                        capacity = args.multi_lora_n_adapters + int(pinned)
                        group.overrides.setdefault("max_loras_per_batch", capacity)
        return config, scaling

    @wraps(blockers)
    def skip_blockers(args: argparse.Namespace) -> list[str]:
        # validate_backend has already renamed the backend and marked the run.
        env = getattr(args, "train_env_vars", None) or {}
        if env.get("LOOM_MILES_BACKEND") != "1":
            return blockers(args)
        return _scoring_pass_blockers(args, blockers)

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

    setattr(arguments.AllConfig, "add_arguments", staticmethod(add_backend))
    setattr(arguments, "parse_args_train_backend", detect_backend)
    setattr(fsdp_args, "load_fsdp_args", load_backend)
    setattr(arguments, "validate_lora_args", validate_backend)
    setattr(arguments.SglangConfig, "parse_args", classmethod(rollout_config))
    setattr(arguments, "_compute_skip_actor_forward_only_blockers", skip_blockers)
    setattr(TrainerSpec, "create", classmethod(create_spec))
    setattr(TrainerSpec, "_loom_patched", True)
