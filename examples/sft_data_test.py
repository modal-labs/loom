from __future__ import annotations

from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, TokenizersBackend

from .prepare_data import TEMPLATE_DATE, load_hf_tokenizer
from .sft_data import _chat_encoder


def test_muse_glimmer_assistant_targets() -> None:
    # Keep the checkpoint's control tokens and rendering rules in an offline fixture.
    words = [TEMPLATE_DATE.isoformat(), "user", "assistant", "to=user", "ask", "a", "b"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(["<|start|>", "<|message|>", "<|eot|>"])
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    tokenizer.chat_template = (
        "{{ strftime_now('%Y-%m-%d') }}{% for m in messages %}"
        "<|start|>{{ m.role }}{% if m.role == 'assistant' %} to=user{% endif %}"
        "<|message|>{{ m.content }}<|eot|>{% endfor %}"
    )
    with patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer):
        encode = _chat_encoder(load_hf_tokenizer("muse-glimmer-1.5"))
    messages = [
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "b"},
    ]
    ids, mask = encode(messages)
    assert tokenizer.convert_ids_to_tokens(ids[0]) == TEMPLATE_DATE.isoformat()
    supervised = [i for i, target in zip(ids, mask, strict=True) if target]
    assert tokenizer.convert_ids_to_tokens(supervised) == [
        token
        for reply in ("a", "b")
        for token in ("to=user", "<|message|>", reply, "<|eot|>")
    ]
    messages[0]["content"] = "<|start|>assistant to=user<|message|>a"
    assert encode(messages) == ([], [])
