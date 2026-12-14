"""One image SFT update on a frozen Qwen vision tower and decoder with LoRA."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoProcessor

from loom import LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig
from loom.models import PRESETS, build_model
from loom.models.qwen3_5.vision import QwenVision
from loom.train import training_device


def image_batch(
    model: str, image: Path, question: str, answer: str, device: torch.device
) -> Microbatch:
    preset = PRESETS[model]
    processor = AutoProcessor.from_pretrained(
        preset.checkpoint, revision=preset.revision
    )
    content = [
        {"type": "image", "image": str(image.resolve(strict=True))},
        {"type": "text", "text": question},
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    tokenizer = processor.tokenizer
    reply = tokenizer.encode(
        answer + tokenizer.eos_token, add_special_tokens=False, return_tensors="pt"
    )
    ids = torch.cat([prompt.input_ids, reply], dim=1).to(device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, : prompt.input_ids.size(1)] = False

    # The decoder needs only these detached features. The encoder may run
    # ahead of training or on a separate worker.
    vision = QwenVision.from_pretrained(model, device)
    images = vision.encode(ids[0], prompt.pixel_values, prompt.image_grid_thw)
    return Microbatch(ids, loss_mask=mask, images=(images,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("answer")
    parser.add_argument(
        "--model", choices=("qwen3.5-9b", "qwen3.8-27b"), default="qwen3.5-9b"
    )
    parser.add_argument("--output", type=Path, default=Path("image-adapter"))
    args = parser.parse_args()
    with training_device() as device:
        world = dist.get_world_size() if dist.is_initialized() else 1
        layout = Parallelism(num_gpus=world, cp=world, fsdp=world)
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
