"""FlashAttention, rotary embeddings and context-parallel attention kernels."""

from enum import StrEnum


class AttentionBackend(StrEnum):
    AUTO = "auto"
    EAGER = "eager"
    FLEX = "flex"
    RELATIVE = "relative"
    FA4 = "fa4"
    SPARSE_MLA = "sparse_mla"
