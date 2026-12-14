"""One image SFT update on a frozen Qwen vision tower and decoder with LoRA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import puhu
import torch
import torch.distributed as dist
from einops import repeat
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoTokenizer

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom.models import build_model
from loom.models.qwen3_5.checkpoint import PRESETS
from loom.models.qwen3_5.vision import QwenVision
from loom.train import training_device


def image_patches(image: Path, config: dict) -> tuple[Tensor, Tensor]:
    """Decode RGB with Puhu, then pack one still image in Qwen merger order."""
    rgb = puhu.open(image).convert("RGB")
    h, w = rgb.height, rgb.width
    if max(h, w) > 200 * min(h, w):
        raise ValueError("Qwen images must have an aspect ratio of at most 200:1")
    patch, merge = config["patch_size"], config["merge_size"]
    # Round to complete groups of patches within the checkpoint's pixel budget.
    stride = patch * merge
    minimum, maximum = config["size"]["shortest_edge"], config["size"]["longest_edge"]
    rows, cols = round(h / stride), round(w / stride)
    pixels = rows * cols * stride**2
    if pixels < minimum or pixels > maximum:
        budget, quantize = (
            (minimum, math.ceil) if pixels < minimum else (maximum, math.floor)
        )
        scale = math.sqrt(budget / (w * h)) / stride
        rows, cols = max(1, quantize(h * scale)), max(1, quantize(w * scale))

    data = torch.frombuffer(bytearray(rgb.to_bytes()), dtype=torch.uint8)
    x = data.view(h, w, 3).permute(2, 0, 1)
    resized = F.interpolate(
        x[None],
        size=(rows * stride, cols * stride),
        mode="bicubic",
        antialias=True,
    )[0]
    mean = torch.tensor(config["image_mean"])[:, None, None] * 255
    std = torch.tensor(config["image_std"])[:, None, None] * 255
    patches = repeat(
        (resized.float() - mean) / std,
        "c (h i p) (w j q) -> (h w i j) (c t p q)",
        i=merge,
        j=merge,
        p=patch,
        q=patch,
        t=config["temporal_patch_size"],
    )
    return patches, torch.tensor([[1, rows * merge, cols * merge]])


def image_batch(
    model: str, image: Path, question: str, answer: str, device: torch.device
) -> Microbatch:
    preset = PRESETS[model]
    tokenizer = AutoTokenizer.from_pretrained(
        preset.checkpoint, revision=preset.revision
    )
    if tokenizer is None:
        raise ValueError(f"Missing tokenizer for {model}")
    path = hf_hub_download(
        preset.checkpoint, "preprocessor_config.json", revision=preset.revision
    )
    config = json.loads(Path(path).read_text())
    patches, grid = image_patches(image, config)
    content = [{"type": "image"}, {"type": "text", "text": question}]
    messages: list[dict] = [{"role": "user", "content": content}]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    placeholder = tokenizer.image_token
    if not isinstance(prompt, str) or prompt.count(placeholder) != 1:
        raise ValueError("Expected exactly one image placeholder")
    count = len(patches) // config["merge_size"] ** 2
    prompt = prompt.replace(placeholder, placeholder * count)
    prefix = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    reply = tokenizer.encode(
        answer + tokenizer.eos_token, add_special_tokens=False, return_tensors="pt"
    )
    ids = torch.cat([prefix, reply], dim=1).to(device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, : prefix.size(1)] = False

    # The decoder needs only these detached features. The encoder may run
    # ahead of training or on a separate worker.
    vision = QwenVision.from_pretrained(model, device)
    images = vision.encode(ids[0], patches, grid)
    return Microbatch(ids, loss_mask=mask, images=(images,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("answer")
    parser.add_argument("--model", choices=tuple(PRESETS), default="qwen3.5-9b")
    parser.add_argument("--output", type=Path, default=Path("image-adapter"))
    args = parser.parse_args()
    with training_device() as device:
        world = dist.get_world_size() if dist.is_initialized() else 1
        ep = world if PRESETS[args.model].has_experts else 1
        layout = Parallelism(num_gpus=world, cp=world, fsdp=world, ep=ep)
        batch = image_batch(args.model, args.image, args.question, args.answer, device)
        model = build_model(
            args.model,
            weights="pretrained",
            device=device,
            max_lora_rank=32,
            parallelism=layout,
        )
        config = TrainingConfig(
            parallelism=layout, head_chunk_size=4096, head_backend="combined"
        )
        with Trainer(model, config, lr=1e-5) as trainer:
            trainer.add_adapter(LoRAConfig(rank=32))
            metrics = trainer.forward_backward(batch)
            trainer.optim_step()
            trainer.save_adapter(args.output)
            totals = torch.stack((metrics["loss_sum"], metrics["target_tokens"]))
            if dist.is_initialized():
                dist.all_reduce(totals)
            if device.index == 0:
                print(
                    f"Loss {float(totals[0] / totals[1]):.4f} over {int(totals[1])} targets"
                )


if __name__ == "__main__":
    main()
