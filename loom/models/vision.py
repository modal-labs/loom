"""Read frozen image encoders independently of decoder sharding and LoRA."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cached_property, partial
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from loom.multimodal import ImageFeatures

from .deepseek_v41.checkpoint import DeepseekV41Preset
from .factory import PRESETS
from .glm5.checkpoint import Glm5Preset
from .inkling2.checkpoint import Inkling2Preset
from .kimi_k2.checkpoint import KimiK2Preset
from .kimi_k3.checkpoint import KimiPreset
from .qwen3_5.checkpoint import HybridPreset

VISION_MODELS = tuple(
    name
    for name, p in PRESETS.items()
    if isinstance(
        p, (HybridPreset, DeepseekV41Preset, KimiK2Preset, KimiPreset, Inkling2Preset)
    )
    or (isinstance(p, Glm5Preset) and p.flash)
)


class VisionCheckpoint:
    """View the vision weights in a pinned preset or a local training snapshot."""

    def __init__(self, name: str, directory: str | Path | None = None) -> None:
        if name not in VISION_MODELS:
            raise ValueError(f"{name} does not support images")
        self.preset = PRESETS[name]
        self.directory = Path(directory) if directory is not None else None

    def path(self, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid checkpoint file {filename!r}")
        if self.directory is not None:
            return self.directory / filename
        return Path(
            hf_hub_download(
                self.preset.checkpoint, filename, revision=self.preset.revision
            )
        )

    @cached_property
    def config(self) -> dict:
        return json.loads(self.path("config.json").read_text())

    @cached_property
    def weight_map(self) -> dict[str, str]:
        return json.loads(self.path("model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def load(
        self,
        keys: Iterable[str],
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Tensor]:
        shards: dict[str, list[str]] = defaultdict(list)
        for key in keys:
            if key not in self.weight_map:
                raise ValueError(f"Missing vision tensor {key}")
            shards[self.weight_map[key]].append(key)
        state = {}
        for shard, names in shards.items():
            with safe_open(self.path(shard), framework="pt", device="cpu") as reader:
                for key in names:
                    state[key] = reader.get_tensor(key).to(device=device, dtype=dtype)
        return state

    def visual(self, device: torch.device | str) -> nn.Module:
        """Load the Hugging Face model.visual tower without constructing the decoder."""
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModel

        if self.config["model_type"] == "qwen4_moe":
            # The released Qwen4 tower shares the Qwen3.5 MoE layout.
            from transformers import Qwen3_5MoeVisionConfig

            config = Qwen3_5MoeVisionConfig.from_dict(self.config["vision_config"])
        else:
            config = AutoConfig.from_pretrained(
                str(self.path("config.json")), local_files_only=True
            ).vision_config
        # Rotary buffers are nonpersistent and must keep their FP32 initialization.
        with init_empty_weights(include_buffers=False):
            tower = AutoModel.from_config(config)
        prefix = "model.visual."
        state = self.load((prefix + k for k in tower.state_dict()), device)
        tower.load_state_dict(
            {k.removeprefix(prefix): v for k, v in state.items()}, assign=True
        )
        return tower.to(device).eval().requires_grad_(False)


def merged_patches(resized: Tensor, config: dict) -> tuple[Tensor, Tensor]:
    """Qwen and GLM expect each merge group contiguous, with repeated still frames."""
    patch, merge = config["patch_size"], config["merge_size"]
    temporal = config["temporal_patch_size"]
    _, h, w = resized.shape
    mean = (
        torch.tensor(config["image_mean"], device=resized.device)[:, None, None] * 255
    )
    std = torch.tensor(config["image_std"], device=resized.device)[:, None, None] * 255
    pixels = (resized.float() - mean) / std
    grid_h, grid_w = h // patch, w // patch
    tiles = pixels.view(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    tiles = tiles.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(-3)
    patches = tiles.expand(*tiles.shape[:-3], temporal, patch, patch)
    return patches.reshape(grid_h * grid_w, -1), torch.tensor([[1, grid_h, grid_w]])


class VisionEncoder:
    """Reusable frozen encoder for one still image per call, independent of the trainer."""

    def __init__(
        self, name: str, device: str | torch.device, directory: str | Path | None = None
    ) -> None:
        from .qwen3_5.vision import QwenVision

        checkpoint = VisionCheckpoint(name, directory)
        preset = checkpoint.preset
        self.device = torch.device(device)
        self._qwen: QwenVision | None = None
        self._features: Callable[[Tensor], Tensor]
        if isinstance(preset, HybridPreset):
            self._qwen = QwenVision.from_pretrained(name, device, directory)
            self._processor = json.loads(
                checkpoint.path("preprocessor_config.json").read_text()
            )
            self.image_token_id = self._qwen.image_token_id
        elif isinstance(preset, (KimiK2Preset, KimiPreset)):
            from .kimi_k3.vision import MoonViT

            self._features = MoonViT(checkpoint, self.device)
            self.image_token_id = checkpoint.config["media_placeholder_token_id"]
        elif isinstance(preset, Glm5Preset):
            from .glm5.vision import encode_image

            config = json.loads(checkpoint.path("processor_config.json").read_text())[
                "image_processor"
            ]
            self._features = partial(
                encode_image, checkpoint.visual(device), config, device=self.device
            )
            self.image_token_id = checkpoint.config["image_token_id"]
        else:
            if isinstance(preset, Inkling2Preset):
                from .inkling2.checkpoint import IMAGE_TOKEN_ID
                from .inkling2.vision import encode_image

                prefixes = ("model.visual.",)
                self.image_token_id = IMAGE_TOKEN_ID
            else:
                from .deepseek_v41.vision import encode_image

                prefixes = ("vision.", "aligner.", "image_")
                self.image_token_id = checkpoint.config["image_token_id"]
            keys = (key for key in checkpoint.weight_map if key.startswith(prefixes))
            weights = checkpoint.load(keys, device)
            self._features = partial(
                encode_image,
                checkpoint.config["vision_config"],
                weights,
                device=self.device,
            )

    @torch.no_grad()
    def encode(self, input_ids: Tensor, rgb: Tensor) -> tuple[Tensor, ImageFeatures]:
        """Expand one placeholder in [T] and bind its image rows to the document.

        Pass uint8 RGB or RGBA pixels in [C,H,W] order on CPU. The returned
        token IDs and features are on the encoder device.
        """
        if (
            input_ids.ndim != 1
            or input_ids.dtype not in (torch.int, torch.long)
            or rgb.device.type != "cpu"
            or rgb.dtype != torch.uint8
            or rgb.ndim != 3
            or rgb.size(0) not in (3, 4)
            or not rgb.numel()
        ):
            raise ValueError(
                "Expected integer IDs [T] and uint8 CPU pixels [3 or 4,H,W]"
            )
        offsets = (input_ids == self.image_token_id).nonzero().flatten()
        if offsets.numel() != 1:
            raise ValueError("Expected exactly one image placeholder")
        i = int(offsets[0])

        def expand(count: int) -> Tensor:
            return torch.cat(
                (input_ids[:i], input_ids[i : i + 1].expand(count), input_ids[i + 1 :])
            ).to(self.device)

        if self._qwen is not None:
            from .qwen3_5.vision import image_patches

            patches, grid = image_patches(rgb, self._processor)
            ids = expand(len(patches) // self._processor["merge_size"] ** 2)
            return ids, self._qwen.encode(ids, patches, grid)
        features = self._features(rgb)
        ids = expand(len(features))
        return ids, ImageFeatures.from_tokens(ids, features, self.image_token_id)
