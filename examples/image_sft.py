"""One image SFT update on a frozen vision tower and decoder with LoRA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import puhu
import torch
import torch.distributed as dist
from torch import Tensor

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom.models import PRESETS, build_model
from loom.models.glm5.checkpoint import Glm5Preset
from loom.models.inkling2.checkpoint import Inkling2Preset
from loom.models.kimi_k2.checkpoint import KimiK2Preset
from loom.models.kimi_k3.checkpoint import KimiPreset
from loom.models.qwen3_5.checkpoint import HybridPreset
from loom.models.vision import VISION_MODELS, VisionEncoder
from loom.train import training_device

from .prepare_data import load_tokenizer


def _pixels(path: Path) -> Tensor:
    image = puhu.open(path)
    image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    data = torch.frombuffer(bytearray(image.to_bytes()), dtype=torch.uint8)
    return data.view(image.height, image.width, -1).permute(2, 0, 1)


def _conversation(
    model: str, question: str, answer: str, height: int, width: int
) -> tuple[list[int], list[int]]:
    """Render one image placeholder. Keep the model-specific assistant delimiters."""
    preset = PRESETS[model]
    tokenizer = load_tokenizer(model)
    content = [{"type": "image"}, {"type": "text", "text": question}]
    messages: list[dict] = [{"role": "user", "content": content}]
    options: dict = dict(tokenize=True, return_dict=False)
    if isinstance(preset, (KimiK2Preset, KimiPreset)):
        options["thinking"] = False
        if isinstance(preset, KimiPreset):
            options["image_prompts"] = [
                f"<|media_begin|>image {width}x{height}<|media_content|><|media_pad|><|media_end|>"
            ]
    else:
        options["enable_thinking"] = False
        if isinstance(preset, Inkling2Preset):
            options["reasoning_effort"] = "none"
    prefix = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, **options
    )
    prefix = cast(list[int], prefix)
    if isinstance(preset, HybridPreset):
        return prefix, tokenizer.encode(
            answer + tokenizer.eos_token, add_special_tokens=False
        )
    messages.append({"role": "assistant", "content": answer})
    full = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **options
    )
    full = cast(list[int], full)
    if isinstance(preset, Inkling2Preset):
        # Inkling omits the assistant header from its generation prompt.
        prefix += tokenizer.encode(
            "<|message_model|><|content_text|>", add_special_tokens=False
        )
    elif isinstance(preset, Glm5Preset):
        # GLM opens a thinking block and omits the final stop marker.
        prefix += tokenizer.encode("</think>", add_special_tokens=False)
        full.append(tokenizer.eos_token_id)
    if full[: len(prefix)] != prefix:
        raise ValueError("The assistant turn must extend the image prompt")
    return prefix, full[len(prefix) :]


@torch.no_grad()
def image_batch(
    model: str,
    image: Path,
    question: str,
    answer: str,
    device: torch.device,
    *,
    directory: Path | None = None,
) -> Microbatch:
    rgb = _pixels(image)
    prefix, reply = _conversation(model, question, answer, rgb.size(1), rgb.size(2))
    if not reply:
        raise ValueError("Expected a nonempty assistant reply")
    encoder = VisionEncoder(model, device, directory)
    tokens, features = encoder.encode(torch.tensor(prefix + reply), rgb)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[-len(reply) :] = True
    return Microbatch(tokens[None], loss_mask=mask[None], images=(features,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("answer")
    parser.add_argument("--model", choices=VISION_MODELS, default="qwen3.5-9b")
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
            trainer.add_adapter(
                LoRAConfig(rank=32, train_mlp=PRESETS[args.model].supports_mlp_lora)
            )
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
