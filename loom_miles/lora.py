"""Shared names for trainer publication and SGLang rollout requests."""

from __future__ import annotations


def adapter_name(slot: int) -> str:
    from miles.utils.lora.utils import LORA_ADAPTER_NAME

    if slot < 0:
        raise ValueError("LoRA slot must be nonnegative")
    return LORA_ADAPTER_NAME if slot == 0 else f"{LORA_ADAPTER_NAME}_{slot}"
