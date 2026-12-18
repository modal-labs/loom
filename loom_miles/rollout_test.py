from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


def test_rollout_routes_the_same_adapter_through_miles_packing() -> None:
    pytest.importorskip("miles")
    from miles.ray.rollout.train_data_conversion import (
        convert_samples_to_train_data,
        split_train_data_by_dp_raw,
    )
    from miles.rollout.base_types import GenerateFnInput
    from miles.utils.args.custom_function import CustomFunctionConfig
    from miles.utils.args.custom_view import ImmutableNamespace
    from miles.utils.args.runtime import RolloutConfig
    from miles.utils.types import Sample

    from loom_miles import rollout

    config = RolloutConfig.model_construct(
        multi_lora_n_adapters=2,
        lora_rank=4,
        sglang_router_ip="localhost",
        sglang_router_port=30000,
        sglang=Mock(models=[], common_value=Mock(return_value=None)),
        router="miles",
        rollout_max_response_len=8,
        use_sampling_support_replay=False,
        grpo_std_normalization=False,
        use_dynamic_global_batch_size=True,
        use_dynamic_batch_size=True,
        custom_convert_samples_to_train_data_path=CustomFunctionConfig(
            path="loom_miles.rollout.convert_samples_to_train_data"
        ),
    )
    args = ImmutableNamespace(**dict(config))
    state = Mock(args=args, processor=None)
    state.tokenizer.encode.return_value = [10, 11]
    response = {
        "text": "x",
        "meta_info": {
            "output_token_logprobs": [(-0.5, 12)],
            "weight_version": "42",
            "finish_reason": {"type": "stop"},
        },
    }
    samples = [
        Sample(
            index=i, group_index=i // 2, metadata={"adapter_slot": slot}, reward=i % 2
        )
        for i, slot in enumerate((1, 1, 0, 0))
    ]
    with patch("loom_miles.rollout.post", return_value=response) as post:
        for sample in samples:
            asyncio.run(rollout.generate(GenerateFnInput(state, sample, {}, False)))
        names = [call.args[1]["lora_path"] for call in post.call_args_list]
        assert names == ["miles_lora_1"] * 2 + ["miles_lora"] * 2
        resumed = Sample(tokens=[10, 11], response_length=1)
        asyncio.run(
            rollout.generate(
                GenerateFnInput(state, resumed, {"max_new_tokens": 1}, True)
            )
        )
        assert resumed.status == Sample.Status.TRUNCATED
        assert post.await_count == len(samples)
        asyncio.run(rollout.generate(GenerateFnInput(state, Sample(), {}, True)))
        assert post.call_args.args[1]["lora_path"] == "miles_lora"

    data = convert_samples_to_train_data(
        args, samples, {}, rollout.convert_samples_to_train_data, None
    )
    assert data["adapter_slots"] == [1, 1, 0, 0]
    assert data["dynamic_global_batch_size"] == 4
    assert data["rewards"] == [-0.5, 0.5] * 2
    assert data["rollout_log_probs"] == [[-0.5]] * 4
    assert all(
        calls[0]["spans"][0]["version"] == "42" for calls in data["weight_versions"]
    )
    for shard in split_train_data_by_dp_raw(args, data, dp_size=2):
        assert shard["n_adapters"] == 2
        assert shard["adapter_slots"] == [0, 1]
        assert [
            samples[i].metadata["adapter_slot"] for i in shard["sample_indices"]
        ] == [0, 1]


def test_training_requires_explicit_valid_adapter_slots() -> None:
    pytest.importorskip("miles")
    from miles.utils.types import Sample

    from loom_miles.rollout import convert_samples_to_train_data

    args = SimpleNamespace(multi_lora_n_adapters=2)
    for value in (None, -1, 2, True, 1.0, "0"):
        sample = Sample(metadata={} if value is None else {"adapter_slot": value})
        with pytest.raises(ValueError, match="adapter_slot"):
            convert_samples_to_train_data(args, [sample])
