"""FlashAttention, rotary embeddings and context-parallel attention kernels."""

from enum import StrEnum


class AttentionBackend(StrEnum):
    AUTO = "auto"
    EAGER = "eager"
    FLEX = "flex"
    FA4 = "fa4"
