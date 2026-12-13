# Supported models

Pass a preset name to `--model` or [`build_model`](factory.py).

| Architecture | Presets | Maximum context |
| --- | --- | ---: |
| [GPT-OSS](gpt_oss/) | `gpt-oss-20b` (default), `gpt-oss-120b` | 131,072 |
| [Qwen3](qwen3/) | `qwen3-4b`, `qwen3-8b`, `qwen3-4b-fp8`, `qwen3-8b-fp8` | 40,960 |

Qwen3 is dense. Leave EP at 1. To adapt the seven attention and MLP projections, freeze the output head.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3-4b-fp8 --no-train-unembed --context-length 8192 --steps 2
```

The FP8 presets require pretrained weights, BF16 activations and LoRA. Loom stores E4M3 weights with one scale per 128×128 block. FSDP shards must align to 128 rows.

Blackwell decodes each projection to BF16 for forward and backward. Hopper uses PyTorch `scaled_mm` for FP8 forward and BF16 for input gradients.
