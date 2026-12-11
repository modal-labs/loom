"""Sink-aware FlashAttention-4 for the independent rows of GPT-OSS training."""


def fa4_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    scaling,
    s_aux,
    sliding_window=None,
    dropout=0.0,
    loom_packed_documents=None,
    **kwargs,
):
    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

    if attention_mask is not None or dropout:
        raise ValueError(
            "Loom FA4 requires independent causal rows with zero attention dropout"
        )
    if not module.is_causal or query.size(-2) != key.size(-2):
        raise ValueError(
            "Loom FA4 expects equally long, causal training queries and keys"
        )
    # FA4 counts the number of previous positions (the current token is additional).
    window = (sliding_window - 1, 0) if sliding_window is not None else (None, None)
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    options = dict(
        softmax_scale=scaling, causal=True, window_size=window, learnable_sink=s_aux
    )
    if (
        loom_packed_documents is None
        or len(loom_packed_documents.physical_lengths) == 1
    ):
        out, _ = flash_attn_func(q, k, v, **options)
    else:
        offsets = loom_packed_documents.cu_seqlens
        longest = max(loom_packed_documents.physical_lengths)
        out, _ = flash_attn_varlen_func(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            max_seqlen_q=longest,
            max_seqlen_k=longest,
            **options,
        )
        out = out.unsqueeze(0)
    return out, None


def register_fa4():
    try:
        from flash_attn.cute import flash_attn_func  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Install flash-attn-4 for the CUDA version used by PyTorch to select --attention fa4"
        ) from error
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    name = "loom_fa4"
    AttentionInterface.register(name, fa4_attention_forward)
    AttentionMaskInterface.register(name, flash_attention_mask)
    return name
