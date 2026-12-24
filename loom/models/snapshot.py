"""Preset snapshot selection and loading for standard safetensors checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import require_training_gpu

from .base import BuildOptions, ModelPreset

if TYPE_CHECKING:
    from safetensors import safe_open

    from .base import Model
    from .gpt_oss.model import GptOss
    from .qwen3.model import Qwen3


def build_pretrained[M: Model](
    preset: ModelPreset,
    options: BuildOptions,
    create: Callable[[], M],
    load_weights: Callable[[M, Path, torch.device], None],
    *,
    require_blackwell: bool = False,
    extra_files: tuple[str, ...] = (),
) -> M:
    """Build a BF16 decoder on meta, then populate only this rank's weights."""
    device = options.device
    if options.dtype != torch.bfloat16:
        raise ValueError(f"{preset.checkpoint} requires BF16 activations")
    if device.type != "meta":
        if options.weights != "pretrained":
            raise ValueError(f"{preset.checkpoint} requires pretrained weights")
        family = require_training_gpu(device)
        if require_blackwell and family != "blackwell":
            raise ValueError(f"{preset.checkpoint} requires Blackwell")
    with meta_init(options.dtype):
        model = create()
    if path := prepare_snapshot(
        model, preset, device, options.directory, extra_files=extra_files
    ):
        load_weights(model, path, device)
    return model.requires_grad_(False)


def prepare_snapshot(
    model: Model,
    preset: ModelPreset,
    device: torch.device,
    directory: Path | None,
    *,
    extra_files: tuple[str, ...] = (),
) -> Path | None:
    """Record the base checkpoint and locate its files unless building on meta."""
    if directory is not None:
        model.base_model_name_or_path = str(directory)
        return None if device.type == "meta" else directory

    model.base_model_name_or_path = preset.checkpoint
    model.base_model_revision = preset.revision
    if device.type == "meta":
        return None

    return Path(
        download_snapshot(preset.checkpoint, preset.revision, extra_files=extra_files)
    )


def download_snapshot(
    checkpoint: str,
    revision: str,
    *,
    weight_pattern: str = "model*.safetensors",
    extra_files: tuple[str, ...] = (),
) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        checkpoint,
        revision=revision,
        allow_patterns=[weight_pattern, ModelPreset.weight_index, *extra_files],
    )


@contextmanager
def meta_init(dtype: torch.dtype) -> Generator[None]:
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            yield
    finally:
        torch.set_default_dtype(previous)


@dataclass(frozen=True, slots=True)
class ParameterTarget:
    """Replace a parameter or buffer by dotted name, optionally on file-backed CPU storage."""

    model: nn.Module
    name: str
    device: torch.device
    dtypes: tuple[torch.dtype, ...] = ()

    @property
    def tensor(self) -> Tensor:
        parent, _, leaf = self.name.rpartition(".")
        return getattr(self.model.get_submodule(parent), leaf)

    def install(self, value: Tensor) -> None:
        parent, _, leaf = self.name.rpartition(".")
        owner = self.model.get_submodule(parent)
        value = value.to(self.device)
        if isinstance(getattr(owner, leaf), nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(owner, leaf, value)


class WeightIndex:
    """Read the index before allocating weights. Open only shards this rank needs."""

    def __init__(
        self,
        directory: Path | Callable[[str], Path],
        *,
        index_name: str = ModelPreset.weight_index,
        allow_single: bool = False,
    ) -> None:
        self.path = directory.joinpath if isinstance(directory, Path) else directory
        index = self.path(index_name)
        self.weight_map: dict[str, str] | None = None
        if not allow_single or index.exists():
            self.weight_map = json.loads(index.read_text()).get("weight_map")
            if not isinstance(self.weight_map, dict):
                raise ValueError(f"Missing or invalid weight_map in {index}")

    def shards(
        self, keys: Iterable[str] | None = None
    ) -> Iterator[tuple[safe_open, list[str]]]:
        """Read selected keys in file order, or validate every shard against its index."""
        from safetensors import safe_open

        strict = keys is None
        by_file: dict[str, set[str]] = defaultdict(set)
        if keys is None:
            if self.weight_map is None:
                with safe_open(
                    self.path("model.safetensors"), framework="pt", device="cpu"
                ) as reader:
                    yield reader, reader.offset_keys()
                return
            keys = self.weight_map
        for key in keys:
            filename = (
                self.weight_map.get(key)
                if self.weight_map is not None
                else "model.safetensors"
            )
            if not isinstance(filename, str):
                raise ValueError(f"Missing checkpoint tensor {key}")
            by_file[filename].add(key)

        for filename, requested in by_file.items():
            if filename in ("", "..") or Path(filename).name != filename:
                raise ValueError(f"Invalid checkpoint shard {filename!r}")
            with safe_open(self.path(filename), framework="pt", device="cpu") as reader:
                ordered = reader.offset_keys()
                if strict:
                    if extra := set(ordered) - requested:
                        raise ValueError(
                            f"Unexpected tensor {min(extra)} in {filename}"
                        )
                else:
                    ordered = [key for key in ordered if key in requested]
                if len(ordered) != len(requested):
                    missing = min(requested.difference(ordered))
                    raise ValueError(
                        f"Missing checkpoint tensor {missing} in {filename}"
                    )
                yield reader, ordered

    def _read(
        self,
        destinations: Mapping[str, Tensor | ParameterTarget],
        read: Callable[[safe_open, str, Tensor], Tensor] | None,
        *,
        strict: bool = False,
    ) -> Iterator[tuple[str, Tensor]]:
        for reader, keys in self.shards(None if strict else destinations):
            for key in keys:
                if key not in destinations:
                    raise ValueError(f"Unexpected checkpoint tensor {key}")
                dest = destinations[key]
                target = dest.tensor if isinstance(dest, ParameterTarget) else dest
                value = (
                    reader.get_tensor(key)
                    if read is None
                    else read(reader, key, target)
                )
                dtypes = dest.dtypes if isinstance(dest, ParameterTarget) else ()
                validate_weight(key, target, value, dtypes)
                yield key, value

    @torch.no_grad()
    def load(
        self,
        destinations: Mapping[str, Tensor | ParameterTarget],
        *,
        read: Callable[[safe_open, str, Tensor], Tensor] | None = None,
        non_blocking: bool = False,
    ) -> None:
        """Stream selected keys into views, parameters or buffers.

        A reader can pair scales, slice owned rows, or decode directly into
        a destination and return that same tensor to avoid a second copy.
        """
        for key, value in self._read(destinations, read):
            dest = destinations[key]
            if isinstance(dest, ParameterTarget):
                dest.install(value)
            elif value is not dest:
                dest.copy_(value, non_blocking=non_blocking)

    @torch.no_grad()
    def assign(
        self,
        model: nn.Module,
        device: torch.device | str,
        *,
        read: Callable[[safe_open, str, Tensor], Tensor],
        strict: bool = True,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        """Use state-dict hooks to rebuild packed parameters from component keys."""
        schema = model.state_dict()
        state = {}
        for key, value in self._read(schema, read, strict=strict):
            if not aliases or key not in aliases:
                state[key] = value.to(device).contiguous()
        for key, source in (aliases or {}).items():
            if source in state:
                state[key] = state[source]
        if missing := schema.keys() - state.keys():
            raise ValueError(
                f"Missing {type(model).__name__} checkpoint tensors: {sorted(missing)}"
            )
        model.load_state_dict(state, strict=True, assign=True)
        model.to(device)  # Move nonpersistent rotary frequencies initialized on CPU.


def dense_parameters(model: nn.Module) -> dict[str, Tensor]:
    """Packed experts have separate checkpoint keys for their data and scales."""
    return {
        key: p
        for key, p in model.named_parameters()
        if not isinstance(p, BlockScaledTensor)
    }


def validate_weight(
    key: str, target: Tensor, value: Tensor, dtypes: tuple[torch.dtype, ...] = ()
) -> None:
    expected = dtypes or (target.dtype,)
    if value.shape != target.shape or value.dtype not in expected:
        raise ValueError(
            f"Invalid tensor {key}: {value.dtype} {value.shape}, expected {expected} {target.shape}"
        )


def load_decoder_weights(
    model: Qwen3 | GptOss,
    checkpoint: str | Path,
    device: torch.device,
    *,
    revision: str | None = None,
    strict_dtype: bool = False,
) -> None:
    """Materialize a meta decoder from a local or pinned Hub checkpoint."""
    if revision is not None:
        checkpoint = download_snapshot(str(checkpoint), revision)
    index = WeightIndex(Path(checkpoint), allow_single=True)

    def read(reader: safe_open, key: str, target: Tensor) -> Tensor:
        value = model.convert_hf_weight(key, reader.get_tensor(key))
        if not strict_dtype and value.is_floating_point():
            return value.to(target.dtype)
        return value

    # HF saves can omit the tied head or include both keys.
    tied = model.backbone.config.tie_word_embeddings
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if tied else None
    index.assign(model, device, read=read, aliases=aliases)
    model.tie_weights()
