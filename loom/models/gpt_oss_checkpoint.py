"""Load the pinned GPT-OSS checkpoint with packed or BF16 expert weights."""

import json
from pathlib import Path
import torch


CHECKPOINT_ID = "openai/gpt-oss-20b"
CHECKPOINT_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"


def load_packed_snapshot(directory, device):
    """Stream released tensors into a meta-initialized decoder, preserving the raw expert bytes."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    from ..layers.mxfp4 import PackedExperts

    directory = Path(directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    config.use_cache = False
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        )
    for layer in model.model.layers:
        layer.mlp.experts = PackedExperts(config, device="meta")
    schema = model.state_dict()
    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if set(index) != set(schema):
        raise ValueError(
            f"Packed checkpoint key mismatch: missing={set(schema) - set(index)}, extra={set(index) - set(schema)}"
        )
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(directory / shard, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if index.get(name) != shard:
                    raise ValueError(f"Unexpected tensor {name} in shard {shard}")
                value = reader.get_tensor(name)
                target = schema[name]
                if value.shape != target.shape or (
                    target.dtype == torch.uint8 and value.dtype != torch.uint8
                ):
                    raise ValueError(
                        f"Invalid packed checkpoint tensor {name}: {value.shape}, {value.dtype}"
                    )
                state[name] = value.to(device=device, dtype=target.dtype)
    model.load_state_dict(state, assign=True, strict=True)
    # Nonpersistent rotary frequencies were initialized on CPU, outside the meta parameters.
    return model.to(device)


def load_pretrained(
    device: str | torch.device, dtype: torch.dtype, *, expert_weights="bf16"
) -> torch.nn.Module:
    if dtype != torch.bfloat16:
        raise ValueError(
            "Pretrained GPT-OSS uses BF16 parameters. Select --dtype bf16."
        )
    if expert_weights == "mxfp4":
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            CHECKPOINT_ID,
            revision=CHECKPOINT_REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
        return load_packed_snapshot(directory, device)
    if expert_weights not in (None, "bf16"):
        raise ValueError("GPT-OSS expert weights must be mxfp4 or bf16")

    from transformers import AutoModelForCausalLM, Mxfp4Config

    return AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_ID,
        revision=CHECKPOINT_REVISION,
        use_safetensors=True,
        quantization_config=Mxfp4Config(dequantize=True),
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="eager",
        use_cache=False,
    )
