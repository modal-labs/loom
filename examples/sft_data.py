"""Stream fresh ShareGPT conversations into packed assistant-only SFT updates."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

import ijson
import numpy as np
import torch

from loom.engine import Microbatch
from loom.kernels.attention.cp_layout import aligned_document_lengths
from loom.models import PRESETS
from loom.parallelism import Parallelism
from loom.token_file import RaggedRows, file_microbatches, plan_packed_batches

from .prepare_data import (
    DATASET,
    DATASET_REVISION,
    LONG_SOURCE_FILE,
    chat_messages,
    encode_chat,
    load_tokenizer,
    sample_lengths,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

type ChatEncoder = Callable[[list[dict[str, str]]], tuple[list[int], list[bool]]]


def _harmony_encoder(tokenizer: PreTrainedTokenizerBase) -> ChatEncoder:
    # The pinned Harmony template supplies the system preamble and first user header.
    first = encode_chat(tokenizer, [{"role": "user", "content": ""}])
    end = tokenizer.convert_tokens_to_ids("<|end|>")
    final = tokenizer.convert_tokens_to_ids("<|return|>")
    if not isinstance(end, int) or not isinstance(final, int):
        raise ValueError("expected GPT-OSS turn markers to be single tokens")
    user = tokenizer.encode("<|start|>user<|message|>", add_special_tokens=False)
    user_turn = [*user, end]
    if first[-len(user_turn) :] != user_turn:
        raise ValueError("unexpected GPT-OSS user message format")
    preamble = first[: -len(user_turn)]
    header = tokenizer.encode(
        "<|start|>assistant<|channel|>final<|message|>", add_special_tokens=False
    )

    def encode(messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
        ids = preamble.copy()
        mask = [False] * len(ids)
        for i, message in enumerate(messages):
            assistant = message["role"] == "assistant"
            prefix = header if assistant else user
            ids.extend(prefix)
            mask.extend([False] * len(prefix))
            content = tokenizer.encode(
                message["content"], add_special_tokens=False, split_special_tokens=True
            )
            ids.extend(content)
            ids.append(final if assistant and i == len(messages) - 1 else end)
            mask.extend([assistant] * (len(content) + 1))
        return ids, mask

    return encode


def _qwen_encoder(tokenizer: PreTrainedTokenizerBase) -> ChatEncoder:
    role = tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
    empty_think = [
        tokenizer.encode(text, add_special_tokens=False)
        for text in ("<think>\n\n</think>\n\n", "<think></think>")
    ]
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(end, int):
        raise ValueError("expected a single Qwen turn-end token")

    def encode(messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
        # Skip literal control sequences so user text cannot create a supervised turn.
        if any(
            marker in m["content"]
            for m in messages
            for marker in ("<|im_start|>", "<|im_end|>")
        ):
            return [], []
        ids = encode_chat(tokenizer, messages)
        mask = [False] * len(ids)
        for i, token in enumerate(ids):
            if token != role[0] or ids[i : i + len(role)] != role:
                continue
            # The role's newline can merge with leading whitespace in the reply.
            start = i + len(role) + 1
            for prefix in empty_think:
                if ids[start : start + len(prefix)] == prefix:
                    start += len(prefix)
                    break
            stop = ids.index(end, start) + 1
            mask[start:stop] = [True] * (stop - start)
        return ids, mask

    return encode


def _delimited_encoder(
    tokenizer: PreTrainedTokenizerBase,
    header: str,
    end: str,
    *,
    include_header: bool = False,
) -> ChatEncoder:
    """Supervise responses and their stop markers in a rendered conversation."""
    prefix = tokenizer.encode(header, add_special_tokens=False)
    stop = tokenizer.get_added_vocab()[end]
    first = tokenizer.convert_ids_to_tokens(prefix[0])
    assert isinstance(first, str)
    markers = (first, end)

    def encode(messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
        # A literal role or stop marker in user content could forge a turn.
        if any(marker in m["content"] for m in messages for marker in markers):
            return [], []
        ids = encode_chat(tokenizer, messages)
        mask = [False] * len(ids)
        for i, token in enumerate(ids):
            if token != prefix[0] or ids[i : i + len(prefix)] != prefix:
                continue
            start = i if include_header else i + len(prefix)
            # Some templates omit the final stop marker.
            try:
                limit = ids.index(stop, start) + 1
            except ValueError:
                limit = len(ids)
            mask[start:limit] = [True] * (limit - start)
        return ids, mask

    return encode


def _mistral_encoder(tokenizer: PreTrainedTokenizerBase) -> ChatEncoder:
    # Tekken encodes literal control strings in content as ordinary text.
    end_inst = tokenizer.convert_tokens_to_ids("[/INST]")

    def encode(messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
        ids = encode_chat(tokenizer, messages)
        mask = []
        assistant = False
        for token in ids:
            mask.append(assistant)
            if token == end_inst:
                assistant = True
            elif token == tokenizer.eos_token_id:
                assistant = False
        return ids, mask

    return encode


def _chat_encoder(tokenizer: PreTrainedTokenizerBase) -> ChatEncoder:
    from transformers.tokenization_mistral_common import MistralCommonBackend

    if isinstance(tokenizer, MistralCommonBackend):
        return _mistral_encoder(tokenizer)
    # Harmony includes its message delimiters in the added vocabulary only.
    markers = tokenizer.get_added_vocab().keys()
    if {"<|channel|>", "<|return|>"} <= markers:
        return _harmony_encoder(tokenizer)
    if {"<|message_model|>", "<|content_model_end_sampling|>"} <= markers:
        # Inkling generates the model role itself.
        return _delimited_encoder(
            tokenizer,
            "<|message_model|>",
            "<|content_model_end_sampling|>",
            include_header=True,
        )
    if {"<|open|>", "<|sep|>", "<|end_of_msg|>"} <= markers:
        return _delimited_encoder(
            tokenizer, "<|open|>response<|sep|>", "<|end_of_msg|>"
        )
    if {"<|assistant|>", "<think>", "</think>", "<|user|>"} <= markers:
        # GLM uses the next user marker as one of its EOS tokens.
        return _delimited_encoder(tokenizer, "<|assistant|><think></think>", "<|user|>")
    if {"<|im_start|>", "<|im_end|>"} <= markers:
        return _qwen_encoder(tokenizer)
    raise ValueError("Unsupported chat format for assistant-only SFT")


def sharegpt_batches(
    *,
    model: str,
    vocab_size: int,
    data: Path | None,
    context_length: int,
    batch_tokens: int,
    pack_tokens: int,
    parallelism: Parallelism,
    rank: int,
    seed: int,
    device: torch.device,
) -> Iterator[list[Microbatch]]:
    """Yield distinct documents per data rank, shared only among CP peers."""
    if not 0 <= rank < parallelism.num_gpus:
        raise ValueError("rank outside the training mesh")
    cp = parallelism.cp
    data_rank = rank // cp
    tokenizer = load_tokenizer(model)
    encode = _chat_encoder(tokenizer)
    if data is None:
        from huggingface_hub import hf_hub_download

        # A remote response can time out while the GPU runs an optimizer step.
        # Workers on the same host share the completed, revision-pinned file.
        data = Path(
            hf_hub_download(
                DATASET,
                LONG_SOURCE_FILE,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
    with data.open("rb") as stream:
        records = ijson.items(stream, "item")
        for step in count():
            lengths = sample_lengths(context_length, batch_tokens, seed + step, cp=cp)
            # SFT's global token ceiling includes all padding across data ranks.
            preferred = cp * PRESETS[model].recurrent_chunk_size if cp > 1 else 1
            if sum(aligned_document_lengths(lengths, preferred)) > batch_tokens:
                preferred = 1
            layout, widths, (start, _), order = plan_packed_batches(
                lengths,
                lengths,
                pack_tokens,
                parallelism.dp,
                data_rank,
                alignment=2 * cp if cp > 1 else 1,
                preferred_alignment=preferred,
            )
            offsets = np.cumsum([0, *lengths], dtype=np.int64)
            tokens = np.empty(offsets[-1], dtype=np.int32)
            mask = np.empty(offsets[-1], dtype=np.bool_)
            pending = sorted((length, i) for i, length in enumerate(lengths))
            # Fit the largest outstanding sampled length, once per conversation.
            for record in records:
                messages = chat_messages(record)
                if len(messages) < 2:
                    continue
                ids, targets = encode(messages)
                pos = bisect_right(pending, (len(ids), len(lengths))) - 1
                if pos < 0:
                    continue
                length, i = pending[pos]
                if not any(targets[:length]):
                    continue
                pending.pop(pos)
                span = slice(offsets[i], offsets[i + 1])
                tokens[span], mask[span] = ids[:length], targets[:length]
                if not pending:
                    break
            if pending:
                return
            yield file_microbatches(
                RaggedRows(tokens, offsets, mask),
                layout,
                start,
                vocab_size,
                device,
                pad_token_id=tokenizer.pad_token_id,
                packed_widths=widths,
                position_limit=context_length,
                document_order=order,
            )
