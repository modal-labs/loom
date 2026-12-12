"""Stream fresh ShareGPT conversations into packed assistant-only SFT updates."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import ijson
import numpy as np
import torch

from .engine import Microbatch
from .models.gpt_oss.checkpoint import CHECKPOINT_ID, CHECKPOINT_REVISION
from .parallelism import Parallelism
from .prepare_data import (
    DATASET,
    DATASET_REVISION,
    LONG_SOURCE_FILE,
    TEMPLATE_DATE,
    chat_messages,
    sample_lengths,
)
from .token_file import RaggedRows, file_microbatches, pack_file_rows


@dataclass(frozen=True)
class _ChatEncoder:
    preamble: Sequence[int]
    user: Sequence[int]
    assistant: Sequence[int]
    end: int
    final: int
    encode_content: Callable[[str], Sequence[int]]
    vocab_size: int
    pad: int

    def conversation(
        self, messages: list[dict[str, str]]
    ) -> tuple[list[int], list[bool]]:
        ids = list(self.preamble)
        mask = [False] * len(ids)
        for i, message in enumerate(messages):
            assistant = message["role"] == "assistant"
            header = self.assistant if assistant else self.user
            ids.extend(header)
            mask.extend([False] * len(header))
            content = self.encode_content(message["content"])
            ids.extend(content)
            ids.append(self.final if assistant and i == len(messages) - 1 else self.end)
            mask.extend([assistant] * (len(content) + 1))
        return ids, mask


def _chat_encoder(model_name: str) -> _ChatEncoder:
    if model_name != "gpt-oss-20b":
        # Bytes 0..255 are literal UTF-8. Control and pad IDs cannot occur in text.
        return _ChatEncoder([], [256], [257], 258, 258, str.encode, 512, 259)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        CHECKPOINT_ID, revision=CHECKPOINT_REVISION
    )
    # The pinned Harmony template supplies the system preamble and first user header.
    first = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        tokenize=True,
        add_generation_prompt=False,
        strftime_now=TEMPLATE_DATE.strftime,
    )
    end = tokenizer.convert_tokens_to_ids("<|end|>")
    user = tokenizer.encode("<|start|>user<|message|>", add_special_tokens=False)
    user_turn = [*user, end]
    if first[-len(user_turn) :] != user_turn:
        raise ValueError("unexpected GPT-OSS user message format")

    def encode_content(content: str) -> list[int]:
        return tokenizer.encode(
            content, add_special_tokens=False, split_special_tokens=True
        )

    return _ChatEncoder(
        first[: -len(user_turn)],
        user,
        tokenizer.encode(
            "<|start|>assistant<|channel|>final<|message|>", add_special_tokens=False
        ),
        end,
        tokenizer.convert_tokens_to_ids("<|return|>"),
        encode_content,
        201088,
        tokenizer.pad_token_id,
    )


def sharegpt_batches(
    *,
    data: Path | None,
    model_name: str,
    context_length: int,
    batch_tokens: int,
    pack_tokens: int,
    parallelism: Parallelism,
    rank: int,
    seed: int,
    device: torch.device,
) -> Iterator[list[Microbatch]]:
    """Yield whole optimizer updates. CP peers read identical rows, DP replicas disjoint rows."""
    if not 0 <= rank < parallelism.world_size:
        raise ValueError("rank outside the training mesh")
    dp_rank = rank // (parallelism.fsdp * parallelism.cp)
    encoder = _chat_encoder(model_name)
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
            lengths = sample_lengths(
                context_length, batch_tokens, seed + step, cp=parallelism.cp
            )
            layout, widths, (start, _) = pack_file_rows(
                lengths,
                lengths,
                pack_tokens,
                parallelism.dp,
                dp_rank,
                alignment=2 * parallelism.cp if parallelism.cp > 1 else 1,
                padded_tokens=batch_tokens,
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
                ids, targets = encoder.conversation(messages)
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
                encoder.vocab_size,
                device,
                pad_token_id=encoder.pad,
                packed_widths=widths,
                position_limit=context_length,
            )
