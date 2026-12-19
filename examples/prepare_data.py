"""Build deterministic, conversation-local token windows from ShareGPT."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast
from urllib.request import urlopen

import numpy as np

from loom.models import MODEL_NAMES, PRESETS
from loom.models.mistral5.checkpoint import Mistral5Preset

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

DATASET = "anon8231489123/ShareGPT_Vicuna_unfiltered"
DATASET_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SOURCE_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
LONG_SOURCE_FILE = "HTML_cleaned_raw_dataset/sg_90k_part1_html_cleaned.json"
TEMPLATE_DATE = date(2025, 8, 5)
MIN_CONTEXT = 512
DEFAULT_CONTEXT = 32768
DEFAULT_CAPACITY = 1 << 20
WINDOW_POLICY = (
    "Read source rows in order. Accept nonempty messages alternating human/gpt from human. "
    "Render each whole conversation with the pinned tokenizer's chat template, a fixed date, "
    "and no generation prompt. Take complete, contiguous, nonoverlapping windows from "
    "offset zero within each conversation, discard its tail, and stop at the requested "
    "number of windows. No padding or cross-conversation joins."
)
RAGGED_POLICY = (
    "Sample one integer length per equal-width stratum across [512, context_length], "
    "using PCG64 with the recorded seed. Shuffle each stratified block and stop before "
    "the next row exceeds the token ceiling, rounding each row up to the recorded "
    "document alignment when charging the budget. Visit unsplit ShareGPT conversations "
    "in source order, using nonempty alternating human/gpt messages from human, the pinned "
    "tokenizer's template, a fixed date, and no generation prompt. Take the largest outstanding "
    "prefix length that fits a conversation, once per source row. Write rows in sampled "
    "order. Store real tokens only. Leave unused capacity empty."
)


def chat_messages(record: object) -> list[dict[str, str]]:
    turns = record.get("conversations") if isinstance(record, dict) else None
    if not isinstance(turns, list):
        return []
    messages = []
    for idx, turn in enumerate(turns):
        expected, role = ("human", "user") if idx % 2 == 0 else ("gpt", "assistant")
        if not isinstance(turn, dict) or turn.get("from") != expected:
            return []
        content = turn.get("value")
        if not isinstance(content, str) or not content.strip():
            return []
        messages.append({"role": role, "content": content})
    return messages


class Mistral5Tokenizer:
    """Tekken v15 for ShareGPT's alternating text-only user and assistant turns."""

    def __init__(self, path: Path) -> None:
        import tiktoken

        data = json.loads(path.read_bytes())
        config = data["config"]
        if config["version"] != "v15":
            raise ValueError("Expected a Tekken v15 tokenizer")
        # Tekken reserves the first IDs for control tokens, before the BPE ranks.
        offset = config["default_num_special_tokens"]
        self.special = {t["token_str"]: t["rank"] for t in data["special_tokens"]}
        self.pad_token_id = self.special["<pad>"]
        self.encoding = tiktoken.Encoding(
            name="tekken-v15",
            pat_str=config["pattern"],
            mergeable_ranks={
                base64.b64decode(t["token_bytes"]): offset + t["rank"]
                for t in data["vocab"]
            },
            special_tokens=self.special,
        )
        effort = data["model_settings_builder"]["reasoning_effort"]["default"]
        settings = json.dumps({"reasoning_effort": effort})
        self.prefix = [
            self.special["<s>"],
            self.special["[MODEL_SETTINGS]"],
            *self.encoding.encode_ordinary(settings),
            self.special["[/MODEL_SETTINGS]"],
        ]

    def encode_chat(
        self, messages: list[dict[str, str]]
    ) -> tuple[list[int], list[bool]]:
        ids = self.prefix.copy()
        mask = [False] * len(ids)
        for message in messages:
            # Literal control strings in content must never start or end a turn.
            content = self.encoding.encode_ordinary(message["content"])
            role = message["role"]
            if role == "assistant":
                turn = [*content, self.special["</s>"]]
            elif role == "user":
                turn = [self.special["[INST]"], *content, self.special["[/INST]"]]
            else:
                raise ValueError(f"Unsupported ShareGPT role: {role}")
            ids.extend(turn)
            mask.extend([role == "assistant"] * len(turn))
        return ids, mask


type ChatTokenizer = PreTrainedTokenizerBase | Mistral5Tokenizer


def load_tokenizer(model: str, *, local_files_only: bool = False) -> ChatTokenizer:
    preset = PRESETS[model]
    if not isinstance(preset, Mistral5Preset):
        return load_hf_tokenizer(model, local_files_only=local_files_only)

    from huggingface_hub import hf_hub_download

    checkpoint, revision = preset.tokenizer_source
    path = hf_hub_download(
        checkpoint, "tekken.json", revision=revision, local_files_only=local_files_only
    )
    return Mistral5Tokenizer(Path(path))


def load_hf_tokenizer(
    model: str, *, local_files_only: bool = False
) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer, TokenizersBackend

    preset = PRESETS[model]
    checkpoint, revision = preset.tokenizer_source
    # A standalone tokenizer directory has no model config for AutoTokenizer
    # to inspect, especially when running from an offline checkpoint cache.
    loader = TokenizersBackend if preset.tokenizer_subfolder else AutoTokenizer
    tokenizer = loader.from_pretrained(
        checkpoint,
        revision=revision,
        subfolder=preset.tokenizer_subfolder,
        # Some pinned releases implement apply_chat_template in the tokenizer.
        trust_remote_code=preset.custom_tokenizer,
        local_files_only=local_files_only,
    )
    if tokenizer is None or not (preset.custom_tokenizer or tokenizer.chat_template):
        raise ValueError(f"No chat template found for {checkpoint}")
    # Freeze the date in the template itself. Harmony and Muse Glimmer use
    # different quotes around the strftime format.
    if isinstance(tokenizer.chat_template, str):
        for expression in ('strftime_now("%Y-%m-%d")', "strftime_now('%Y-%m-%d')"):
            tokenizer.chat_template = tokenizer.chat_template.replace(
                expression, json.dumps(TEMPLATE_DATE.isoformat())
            )
    # Some releases include the vocabulary entries without assigning aliases.
    markers = tokenizer.get_added_vocab()
    if tokenizer.pad_token is None and "<|endoftext|>" in markers:
        tokenizer.pad_token = "<|endoftext|>"
    if tokenizer.eos_token is None and "<|content_model_end_sampling|>" in markers:
        tokenizer.eos_token = "<|content_model_end_sampling|>"
    return tokenizer


def encode_chat(tokenizer: ChatTokenizer, messages: list[dict[str, str]]) -> list[int]:
    if isinstance(tokenizer, Mistral5Tokenizer):
        return tokenizer.encode_chat(messages)[0]
    # A single tokenized chat without a return dictionary yields flat token IDs.
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=False,
    )
    return cast(list[int], ids)


def tokenized_conversations(
    records: Iterable[object], tokenizer: ChatTokenizer
) -> Iterator[tuple[int, list[int]]]:
    for ordinal, record in enumerate(records):
        messages = chat_messages(record)
        if not messages:
            continue
        yield ordinal, encode_chat(tokenizer, messages)


def select_windows(
    records: Iterable[object],
    tokenizer: ChatTokenizer,
    seq_len: int,
    sequences: int,
) -> tuple[np.ndarray, list[int]]:
    if seq_len < 2 or sequences < 1:
        raise ValueError("seq_len must be at least 2 and sequences must be positive")
    windows = np.empty((sequences, seq_len), dtype="<i4")
    source_rows = []
    filled = 0
    for ordinal, ids in tokenized_conversations(records, tokenizer):
        count = min(len(ids) // seq_len, sequences - filled)
        if count == 0:
            continue
        windows[filled : filled + count] = np.asarray(
            ids[: count * seq_len], dtype="<i4"
        ).reshape(count, seq_len)
        source_rows.append(ordinal)
        filled += count
        if filled == sequences:
            return windows, source_rows
    raise ValueError(
        f"Source exhausted after {filled} of {sequences} requested windows"
    )


def sample_lengths(
    context_length: int, global_batch_tokens: int, seed: int, *, cp: int = 1
) -> list[int]:
    """Return the longest prefix of sampled documents that fits after CP padding."""
    if not MIN_CONTEXT <= context_length <= global_batch_tokens:
        raise ValueError("require 512 <= context_length <= global_batch_tokens")
    if cp < 1:
        raise ValueError("CP degree must be positive")
    alignment = 2 * cp if cp > 1 else 1
    rng = np.random.Generator(np.random.PCG64(seed))
    block_size = max(1, round(2 * global_batch_tokens / (MIN_CONTEXT + context_length)))
    # The discrete uniform distribution also covers contexts with fewer lengths than rows.
    edges = np.linspace(MIN_CONTEXT, context_length + 1, block_size + 1, dtype=np.int64)
    low = edges[:-1]
    high = np.maximum(edges[1:], low + 1)
    remaining = global_batch_tokens
    lengths = []
    while True:
        for length in rng.permutation(rng.integers(low, high)).tolist():
            physical_length = length + (-length % alignment)
            if physical_length > remaining:
                if not lengths:
                    raise ValueError(
                        "the first CP-aligned document exceeds the batch token ceiling"
                    )
                return lengths
            lengths.append(length)
            remaining -= physical_length


def select_prefixes(
    records: Iterable[object],
    tokenizer: ChatTokenizer,
    lengths: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    pending = sorted((length, idx) for idx, length in enumerate(lengths))
    offsets = np.array([0, *np.cumsum(lengths)], dtype="<i8")
    tokens = np.empty(offsets[-1], dtype="<i4")
    source_rows = [-1] * len(lengths)
    for ordinal, ids in tokenized_conversations(records, tokenizer):
        pos = bisect_right(pending, (len(ids), len(lengths))) - 1
        if pos < 0:
            continue
        length, idx = pending.pop(pos)
        tokens[offsets[idx] : offsets[idx + 1]] = ids[:length]
        source_rows[idx] = ordinal
        if not pending:
            return tokens, offsets, source_rows
    raise ValueError(
        f"Source exhausted with {len(pending)} requested lengths still unfilled"
    )


def prepare(
    output: Path,
    seq_len: int = 512,
    sequences: int = 2048,
    *,
    model: str = "gpt-oss-20b",
    context_length: int | None = None,
    global_batch_tokens: int = DEFAULT_CAPACITY,
    seed: int = 42,
    cp: int = 1,
) -> dict[str, Any]:
    import ijson

    if output.suffix == ".npz" and context_length is None:
        context_length = DEFAULT_CONTEXT
    suffix = ".npy" if context_length is None else ".npz"
    if output.suffix != suffix:
        raise ValueError(f"output must have a {suffix} extension for this mode")
    if context_length is None and cp != 1:
        raise ValueError("CP-aware sampling requires variable-length NPZ rows")
    lengths = (
        sample_lengths(context_length, global_batch_tokens, seed, cp=cp)
        if context_length is not None
        else None
    )
    source_file = SOURCE_FILE if context_length is None else LONG_SOURCE_FILE
    source_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/{source_file}"
    checkpoint, revision = PRESETS[model].tokenizer_source
    tokenizer = load_tokenizer(model)
    with urlopen(source_url, timeout=120) as response:
        records = ijson.items(response, "item")
        if context_length is None:
            tokens, source_rows = select_windows(records, tokenizer, seq_len, sequences)
            extra = {}
        else:
            assert lengths is not None
            tokens, offsets, source_rows = select_prefixes(records, tokenizer, lengths)
            frequencies, edges = np.histogram(
                lengths, bins=8, range=(MIN_CONTEXT, context_length + 1)
            )
            alignment = 2 * cp if cp > 1 else 1
            extra = {
                "format": "ragged",
                "sequence_count": len(lengths),
                "batch_tokens": global_batch_tokens,
                "padding_tokens": sum(-n % alignment for n in lengths),
                "min_seq_len": MIN_CONTEXT,
                "max_seq_len": context_length,
                "observed_min_seq_len": min(lengths),
                "observed_max_seq_len": max(lengths),
                "length_histogram": {
                    "edges": edges.tolist(),
                    "counts": frequencies.tolist(),
                },
                "seed": seed,
                "cp": cp,
                "document_alignment": alignment,
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        if context_length is None:
            np.save(staged, tokens, allow_pickle=False)
        else:
            np.savez(staged, tokens=tokens, offsets=offsets)
        with staged.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        metadata = {
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "source_file": source_file,
            "source_url": source_url,
            "dataset_card_license": "apache-2.0",
            "dataset_card_url": f"https://huggingface.co/datasets/{DATASET}/blob/{DATASET_REVISION}/README.md",
            "tokenizer": checkpoint,
            "tokenizer_revision": revision,
            "template_date": TEMPLATE_DATE.isoformat(),
            "window_policy": WINDOW_POLICY if context_length is None else RAGGED_POLICY,
            "selected_conversations": len(source_rows),
            "source_rows": source_rows,
            "source_rows_indexing": "zero-based ordinals in source JSON array",
            "dtype": tokens.dtype.name,
            "shape": list(tokens.shape),
            "real_input_tokens": tokens.size,
            **extra,
            "bytes": staged.stat().st_size,
            "sha256": digest,
        }
        sidecar = staged.with_suffix(".json")
        sidecar.write_text(json.dumps(metadata, indent=2) + "\n")
        staged.replace(output)
        sidecar.replace(output.with_suffix(".json"))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="gpt-oss-20b")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=".npz for the canonical variable-length batch, .npy for fixed windows",
    )
    parser.add_argument(
        "--seq-len", type=int, help="fixed NPY window length (default 512)"
    )
    parser.add_argument(
        "--sequences", type=int, help="fixed NPY window count (default 2048)"
    )
    parser.add_argument(
        "--context-length",
        type=int,
        help=f"sample NPZ row lengths from 512 to N (default {DEFAULT_CONTEXT})",
    )
    parser.add_argument(
        "--batch-tokens",
        "--global-batch-tokens",
        type=int,
        help=f"NPZ token ceiling including CP alignment (default {DEFAULT_CAPACITY})",
    )
    parser.add_argument(
        "--seed", type=int, help="ragged length sampler seed (default 42)"
    )
    parser.add_argument(
        "--cp",
        type=int,
        help="context-parallel degree for NPZ sampling. Reserve per-document zigzag padding for CP > 1 (default 1)",
    )
    args = parser.parse_args()
    if args.output.suffix == ".npz" and (
        args.seq_len is not None or args.sequences is not None
    ):
        parser.error("--seq-len and --sequences select fixed NPY windows")
    if args.output.suffix == ".npy" and (
        args.context_length is not None
        or args.batch_tokens is not None
        or args.seed is not None
        or args.cp is not None
    ):
        parser.error(
            "--context-length, --batch-tokens, --seed and --cp select variable-length NPZ rows"
        )
    meta = prepare(
        args.output,
        512 if args.seq_len is None else args.seq_len,
        2048 if args.sequences is None else args.sequences,
        model=args.model,
        context_length=args.context_length,
        global_batch_tokens=DEFAULT_CAPACITY
        if args.batch_tokens is None
        else args.batch_tokens,
        seed=42 if args.seed is None else args.seed,
        cp=1 if args.cp is None else args.cp,
    )
    print(
        f"{args.output}: {meta['real_input_tokens']} real tokens, "
        f"{meta.get('padding_tokens', 0)} padding tokens, sha256 {meta['sha256']}"
    )


if __name__ == "__main__":
    main()
