"""Route single-turn Miles requests and training rows to the same LoRA slot."""

from __future__ import annotations

from typing import Any

from miles.ray.rollout.train_data_conversion import (
    convert_samples_to_train_data as miles_train_data,
)
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_prompt_ids_from_sample,
    compute_request_payload,
    compute_routing_headers,
    update_sample_from_response,
)
from miles.utils.function_registry import load_function
from miles.utils.http_utils import post
from miles.utils.media_refs import has_media
from miles.utils.types import Sample

from .lora import adapter_name


def _slot(args: Any, sample: Sample, *, evaluation: bool = False) -> int:
    slot = (sample.metadata or {}).get("adapter_slot", 0 if evaluation else None)
    count = args.multi_lora_n_adapters
    if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < count:
        raise ValueError(
            f"Sample {sample.index} requires metadata['adapter_slot'] "
            f"to be an integer in [0, {count}), got {slot!r}"
        )
    return slot


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, sample = input.args, input.sample
    slot = _slot(args, sample, evaluation=input.evaluation)
    if has_media(sample.multimodal_inputs):
        raise ValueError("Loom's Miles rollout supports text inputs")
    params = input.sampling_params
    if sample.response_length:
        # A partial rollout already contains both the prompt and generated text.
        tokens = sample.tokens
        limit = params.get("max_new_tokens", args.rollout_max_response_len)
        params = {**params, "max_new_tokens": limit - sample.response_length}
    else:
        tokens = compute_prompt_ids_from_sample(input.state, sample)
    payload, status = compute_request_payload(
        args,
        input_ids=tokens,
        sampling_params=params,
        evaluation=input.evaluation,
        kv_cache_namespace=sample.kv_cache_namespace,
        request_priority=sample.request_priority,
    )
    if payload is None:
        assert status is not None
        sample.status = status
    else:
        payload["lora_path"] = adapter_name(slot)
        url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        output = await post(url, payload, headers=compute_routing_headers(args, sample))
        await update_sample_from_response(
            args,
            sample,
            payload=payload,
            output=output,
            tokenizer=input.state.tokenizer,
        )
    return GenerateFnOutput(samples=sample)


def convert_samples_to_train_data(args: Any, samples: list[Sample]) -> dict:
    slots = [_slot(args, sample) for sample in samples]
    # Miles calls custom converters after trimming the rollout to one dynamic
    # step, without passing its computed batch size.
    metadata = {}
    if args.use_dynamic_global_batch_size:
        metadata["dynamic_global_batch_size"] = len(
            {s.rollout_id if s.rollout_id is not None else s.index for s in samples}
        )
    data = miles_train_data(
        args,
        samples,
        metadata=metadata,
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=load_function(
            args.custom_reward_post_process_path
        ),
    )
    data["adapter_slots"] = slots
    return data
