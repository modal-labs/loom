from __future__ import annotations

from unittest.mock import Mock

from transformers.tokenization_mistral_common import MistralCommonBackend

from .sft_data import _chat_encoder


def test_tekken_turn_mask() -> None:
    tokenizer = Mock(spec=MistralCommonBackend)
    tokenizer.convert_tokens_to_ids.return_value = 4
    tokenizer.eos_token_id = 2
    # Model settings, two complete turns, and a final user prompt.
    tokens = [1, 36, 3745, 37, 3, 5280, 4, 54896, 2, 3, 1459, 4, 126395, 2, 3, 5280, 4]
    tokenizer.apply_chat_template.return_value = tokens
    ids, mask = _chat_encoder(tokenizer)([])
    assert ids == tokens
    assert [t for t, keep in zip(ids, mask, strict=True) if keep] == [
        54896,
        2,
        126395,
        2,
    ]
    tokenizer.convert_tokens_to_ids.assert_called_once_with("[/INST]")
