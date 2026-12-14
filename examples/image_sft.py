"""One Qwen image SFT update with a frozen vision tower and a rank-32 adapter."""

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
from loom.models.qwen3_5.checkpoint import HybridPreset
from loom.models.vision import VisionEncoder
from loom.train import training_device

from .prepare_data import load_tokenizer

QWEN_MODELS = tuple(
    name for name, preset in PRESETS.items() if isinstance(preset, HybridPreset)
)


def _pixels(path: Path) -> Tensor:
    image = puhu.open(path)
    image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    data = torch.frombuffer(bytearray(image.to_bytes()), dtype=torch.uint8)
    return data.view(image.height, image.width, -1).permute(2, 0, 1)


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
    if model not in QWEN_MODELS:
        raise ValueError("This example uses Qwen's image chat template")
    tokenizer = load_tokenizer(model)
    content = [{"type": "image"}, {"type": "text", "text": question}]
    messages: list[dict] = [{"role": "user", "content": content}]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=False,
    )
    reply = tokenizer.encode(answer + tokenizer.eos_token, add_special_tokens=False)
    ids = torch.tensor(cast(list[int], prompt) + reply)

    encoder = VisionEncoder(model, device, directory)
    tokens, features = encoder.encode(ids, _pixels(image))
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[-len(reply) :] = True
    return Microbatch(tokens[None], loss_mask=mask[None], images=(features,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("answer")
    parser.add_argument("--model", choices=QWEN_MODELS, default="qwen3.5-9b")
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
