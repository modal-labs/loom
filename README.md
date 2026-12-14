# Loom

Loom is a multi-LoRA training backend for [Spindle](https://github.com/modal-labs/spindle).

## Philosophy

- Use FSDP, EP (MoonEP-style) and CP (AllGather-KV).
- Training is bitwise deterministic. Be careful with numerics, and use SR.
- Always LoRA-first. Run frozen base models at quantized precision.
- Use combined batches with masks, not padding.
- Focus on Blackwell performance (B200/GB200, B300/GB300).

## Train with Miles

Install Loom in the Miles environment on the Ray driver and workers. The wheel includes [`loom_miles`](loom_miles/). Add the [Miles checkout](https://github.com/radixark/miles/tree/43fc1b7e1ae493f3cb9c76a587b2394048ebd0f8) to `PYTHONPATH`.

In Python, patch Miles before parsing arguments and pass `--train-backend loom`.

```python
import loom_miles

loom_miles.patch_miles()
```

Replace `/data/rollout.pt` with 10 GPT-OSS samples saved via `--save-debug-rollout-data`. Replaying this batch for six SFT steps reached 34% BF16-relative MFU on two B300s.

```bash
python -m loom_miles.train \
    --hf-checkpoint openai/gpt-oss-20b \
    --actor-num-nodes 1 --actor-num-gpus-per-node 2 \
    --context-parallel-size 2 --expert-model-parallel-size 2 --dp-replicate-size 1 \
    --load-debug-rollout-data /data/rollout.pt --disable-rollout-global-dataset \
    --num-rollout 6 --rollout-batch-size 10 --global-batch-size 10 --micro-batch-size 10 \
    --loss-type sft_loss --log-probs-backend fused \
    --lora-rank 32 --target-modules attn,mlp,unembed --experts-shared-outer-loras \
    --lr 1e-4 --clip-grad 1.0
```

With `--use-dynamic-batch-size`, Miles packs each microbatch up to `--max-tokens-per-gpu` tokens per GPU. Budgets tuned for other trainers are often 8,192 or less, which leaves the GPUs waiting on kernel launches, so Loom warns below 16,384. Use the largest budget that fits in memory.

The [fixed-batch benchmark](#benchmark-a-fixed-batch) below replays the same 131,072 tokens of 8,192-token documents per step through pretrained GPT-OSS-20B with rank-32 LoRA on two B300s (CP2 EP2, MXFP4 experts). Only the microbatch size changes.

| Tokens per GPU per microbatch | Peak GiB/GPU | MFU | Tokens/s/GPU |
| ---: | ---: | ---: | ---: |
| 4,096 | 23.2 | 8.90% | 11,606 |
| 8,192 | 29.9 | 17.60% | 22,940 |
| 16,384 | 43.1 | 29.74% | 38,761 |
| 32,768 | 69.6 | 35.29% | 46,002 |
| 65,536 | 122.6 | 37.85% | 49,327 |

```bash
LOOM_GPU=B300:2 uv run modal run modal_bench.py \
    --model gpt-oss-20b --weights pretrained --cp 2 --ep 2 --expert-compute mxfp4 \
    --fuse-dense --head-backend combined --head-chunk-size 4096 \
    --seq-len 8192 --microbatch-size 4 --microbatches 4 --warmup 1 --steps 3
```

Each CP2 microbatch holds `--microbatch-size` documents split across both GPUs. Keep the product with `--microbatches` at 16 to hold the step size fixed. Small microbatches are bound by kernel launches, so their throughput also varies with the host CPU.

## Run ShareGPT SFT

The [SFT example](examples/train.py) trains rank-32 LoRA on `gpt-oss-20b` by default. The [data loader](examples/sft_data.py) uses each model’s chat template and supervises assistant replies and their end markers. [See all supported models](loom/models/).

Use Python 3.13+ (3.14 on Modal). From a Loom checkout, run `uv run modal setup` once if needed.

```bash
uv sync
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --cp 2 --ep 2 --expert-compute mxfp4 --context-length 8192 --steps 2
```

Each GPU gets half the tokens and owns 16 experts per GPT-OSS-20B layer. Loom balances routed work across both GPUs. For Grace Blackwell, set `LOOM_GPU=GB200:2`. On local Blackwell GPUs, pass the same flags to `uv run python -m examples.train --num-gpus 2`.

| Option | What it controls |
| --- | --- |
| `--batch-tokens` | Global token cap per step, including CP alignment (default 1,048,576). Unused capacity stays empty. |
| `--microbatch-tokens` | Token cap per CP group before sharding, including padding (default 65,536). |
| `--context-length` | Maximum tokens per document. Defaults to 32,768 when the batch permits. |
| `--no-train-attn`, `--no-train-mlp`, `--no-train-unembed` | Disable attention, MLP or output head adapters. Keep at least one enabled. |
| `--head-chunk-size` | Tokens per chunk (default 4,096). Each rank alternates forward and backward with full-vocabulary FP32 logits. |
| `--data` | Local ShareGPT JSON array. Defaults to the pinned dataset. |
| `--output-dir` | Save an adapter, or a distributed checkpoint if EP or FSDP exceeds one. Modal downloads it here. |

The [packer](loom/token_file.py) keeps documents whole, resets positions and masks attention and loss across boundaries. Data ranks run equal numbers of backward passes. CP peers exchange keys and values.

### Activation checkpointing

`--activation-checkpointing` applies to every decoder layer. Training and benchmarks default to `preact_mxfp8` ([`ActivationCheckpointing.PREACT_MXFP8`](loom/train.py)).

| Policy | What backward recomputes |
| --- | --- |
| `preact_mxfp8` | SwiGLU from MXFP8 gate/up values, including LoRA updates |
| `preact_bf16` | SwiGLU from uncompressed BF16 gate/up values |
| `layer` | Entire layer, including attention, CP communication and MoE |
| `layer_offload` | Same replay as `layer`, with inputs saved in pinned host memory |

`layer_offload` trades host memory and two transfers per saved input for lower GPU memory use. Attention residual block boundaries stay on the GPU.

Both `preact_*` policies keep attention state and any routing metadata. MXFP8 compression can change SwiGLU gradients. On Blackwell, MXFP8 and FP4 peer LoRA kernels replay the down projection for router gradients. With MXFP8 saves, they retain its exact packed input.

## Benchmark a fixed batch

The benchmark replays one batch and scores every next token within each document. Set `--model` to a training preset or `package.module:factory`. Weights default to seeded random initialization. Frozen quantized presets require `--weights pretrained` and LoRA.

```bash
uv run python -m examples.prepare_data --context-length 32768 --cp 2 \
    --output .bench-data/sharegpt.npz
LOOM_GPU=B300:2 uv run modal run modal_bench.py \
    --model gpt-oss-20b --weights pretrained --token-file .bench-data/sharegpt.npz \
    --cp 2 --ep 2 --expert-compute mxfp4 --microbatch-tokens 131072 \
    --fuse-dense --head-backend combined --head-chunk-size 4096 \
    --warmup 1 --steps 2 --output result.json
```

Set `LOOM_GPU=GB200:16` to benchmark on four hosts sharing one NVLink fabric. For offline runs, set `LOOM_HF_VOLUME` to a Modal Volume containing a Hugging Face Hub cache at its root. Loom mounts it read-only and requests 320 GiB of host RAM per full GB200 or B300 node.

The [generator](examples/prepare_data.py) samples lengths roughly uniformly from 512 to the context cap. Match `--model` and `--cp` for generation and replay, and keep the JSON manifest beside the token file. For synthetic data, omit the file and use `--microbatches 2 --seq-len 256,128`.

Set `train_attn`, `train_mlp` and `train_unembed` in `--lora-adapters` to select targets. For example, `--lora-adapters '[{"rank":32,"train_unembed":false}]'` freezes the head.

### Metrics and traces

SFT restores training state after warmup. Each step reports wall time, peak memory, token counts and MFU with and without padding. MFU measures [model FLOPs](loom/flops.py) per second against the GPUs’ combined [dense BF16 peak](loom/hardware.py), even for quantized runs.

Custom models must implement [`flop_count(batch: FlopBatch) -> FlopCount`](loom/flops.py). Use `device="meta"` to estimate work before loading weights. Omit `lora` for full training or set `forward_only=True` for scoring. Loom omits MFU if a document mixes adapter ranks or targets.

```python
from loom import LoRAConfig
from loom.flops import FlopBatch
from loom.models import build_model

model = build_model("gpt-oss-20b", device="meta")
batch = FlopBatch(lengths=(8192, 16384), lora=LoRAConfig(rank=32))
work = model.flop_count(batch)
print(work.forward, work.backward_activation, work.backward_weight)
```

SFT traces a separate replay per rank. Open `traces/rank-0000.json.gz` in [Perfetto](https://ui.perfetto.dev/) or skip capture with `--no-trace`. Benchmarks opt in with `--trace-dir traces`.

- `--trace-activities cpu,cuda` (default) records both timelines and labels GPU work. Use `cuda` for GPU events alone, without Loom labels.
- `--trace-stacks` adds Python call sites to CPU operators.
- `--trace-mode phases` shows microbatches and optimizer phases. The default labels layers and head chunks.

## Configure a model

Models define architecture and checkpoint layout using shared [layers](loom/layers/) and [kernels](loom/kernels/). A custom [factory](loom/models/factory.py) accepts `device` and `dtype` and returns an `nn.Module` with `vocab_size`. Its forward pass maps `[B, S]` IDs to `[B, S, V]` logits. Set `LOOM_MODEL_PACKAGE` to include the package on Modal.

[Parallelism](loom/parallelism.py) takes `num_gpus`, `cp`, `ep` and `fsdp` as keywords. Each degree must divide `num_gpus`. CP and EP are independent. There are `num_gpus // cp` data ranks and `fsdp` dense weight shards. When `fsdp > ep`, `ep` must divide `fsdp` and each expert spans `fsdp // ep` GPUs.

For EP groups with mutual GPU access, Loom defaults to `--ep-backend peer`. Across hosts this requires a single verified NVLink fabric. Use `--ep-backend torch` for all-to-all.

Both transports use a [MoonEP-style planner](loom/kernels/moe/placement.py). It balances expert assignments across ranks without dropping routes or requiring a capacity factor. Temporary replicas send gradients back to the original owners.

With `--fsdp` greater than one, configure each direction independently.

- `--fsdp-all-gather native` (default) preserves stored formats. `mxfp8` compresses sharded FP32 and BF16 matrices, including frozen weights. Rounding can change routing. Packed experts stay intact.
- `--fsdp-reduce-scatter fp32` is the default and recommended for LoRA. `mxfp8_a2a` uses stochastic rounding, MXFP8 all-to-all and FP32 accumulation. Replica all-reduces stay in FP32.

LoRA and BF16/FP16 full training keep FP32 masters and AdamW moments. LoRA gradients also use FP32.

Benchmarks report the resolved [per-parameter policies](loom/parameter_policy.py) under `numerics`.

For GPT-OSS, `--expert-weights` selects the checkpoint format. `--expert-compute` selects BF16, MXFP8, MXFP4 or NVFP4. Blackwell runs all four natively. Hopper decodes quantized experts to BF16. Benchmarks report requested precision, storage and compute separately.

### Prepare a training step

Pass the same `Parallelism` to `build_model` and [`TrainingConfig`](loom/train.py). Use one `prepare_training` context per run. It sets up kernels, process groups, sharding and the optimizer, then releases peer memory on exit.

Custom models select kernels via `configure_training(config)` and expose blocks via `decoder_layers()`. EP uses `expert_sharded_parameters()` for ownership and `expert_banks()` for expert FSDP.

### Multiple adapters

Pass one adapter index per document. Loom groups documents by adapter before packing. Unused adapters keep their weights and optimizer state.

```python
import torch
from loom import LoRAConfig
from loom.engine import Microbatch
from loom.models import build_model
from loom.train import TrainingConfig, prepare_training

model = build_model(
    "gpt-oss-20b",
    device="cuda",
    dtype=torch.bfloat16,
    weights="pretrained",
    expert_weights="mxfp4",
    lora_adapters=[LoRAConfig(rank=8), LoRAConfig(rank=16, train_unembed=False)],
)
ids = torch.randint(model.vocab_size, (3, 128), device="cuda")
batch = Microbatch(ids, adapter_slots=torch.tensor([1, 0, 1], device="cuda"))
config = TrainingConfig(head_chunk_size=4096, head_backend="combined")
with prepare_training(model, config, lr=1e-4) as training:
    training.warmup([batch])
    result = training.step([batch])
```

### Dynamically loading adapters

Set `num_adapters` and `max_lora_rank` to reserve space. Adapters can use any targets and any positive rank up to the limit. Multiples of 8 avoid alignment padding in grouped BF16 kernels.

Using the imports, batches and config above, save one adapter and reload it alongside another.

```python
model = build_model(
    "gpt-oss-20b", weights="pretrained", expert_weights="mxfp4",
    num_adapters=2, max_lora_rank=32,
)
with prepare_training(model, config, lr=1e-4) as training:
    training.add_adapter(LoRAConfig(rank=16), adapter_slot=0, seed=42)
    training.step([Microbatch(ids)])  # Defaults to index 0.
    training.save_adapter("adapter-16", adapter_slot=0)
    training.remove_adapter(adapter_slot=0)
    training.add_adapter(LoRAConfig(rank=8, train_mlp=False), adapter_slot=0, seed=27)
    training.load_adapter("adapter-16", adapter_slot=1)
    training.step([batch])  # Uses both adapters.
```

Make identical calls on all ranks between steps. `model.lora_adapters` shows `None` for vacant indices. Loading infers rank and targets. Removing or replacing an adapter clears its gradients and AdamW history. To resume, restore `TrainingState` with the same capacity.

Each index reserves FP32 weights for all targets at maximum rank. AdamW allocates moments on first use. EP partitions expert factors. FSDP leaves dynamic adapters unsharded. Snapshots store only active weights at their logical rank. For fixed adapters, `lora_adapters` allocates exact sizes.

For custom losses, pass `head_chunk_size` and `target_ids` shaped `[B, S]` or `[B, S, K]`. The [chunked head](loom/layers/head.py) returns differentiable scores of the same shape. Use `combined` for BF16 LoRA with FP32 logits or `fused` for a frozen head with one target per row.

### Routed experts

[`build_moe_plan`](loom/layers/moe.py) selects [kernels](loom/kernels/moe/) and sets up reusable communication buffers. Pass weights to `run_moe` each time so FSDP can release them after forward.

```python
from loom.layers import build_moe_plan, run_moe

plan = build_moe_plan(device, activation="swiglu")
try:
    output = run_moe(plan, states, expert_ids, scores, gate_up, down)
    loss_fn(output).backward()
finally:
    plan.close()
```

Pass states `[T, H]`, expert IDs and scores `[T, K]`, interleaved gate/up weights `[E, 2I, H]` and down weights `[E, H, I]`. Use `group` for EP and `peer=MoEWorkspace(...)` for NVLink. Compatible layers can share a plan. Close it on all ranks after the last backward pass.

Hopper and Blackwell pipeline gate/up reads over NVLink. Down and input-gradient GEMMs write directly to source GPUs. Trainable MXFP8 weights need a separate return step for FP32 weight gradients.

| Frozen expert format | Blackwell | Hopper |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| MXFP8 | MXFP8 | Decode to BF16 |
| NVFP4 or MXFP4 | FP4 forward, MXFP8 input gradients | Decode to BF16 |
| FP8 with 128×128 blocks | MXFP8 if both banks convert exactly, otherwise BF16 | Decode to BF16 |

[`FP8BlockWeight`](loom/kernels/moe/fp8_block.py) pairs E4M3 values with FP32 or UE8M0 `weight_scale_inv` for `DType.FP8_BLOCK`. `from_gate_up(gate, up)` preserves separate scales. Call `as_native()` on both banks at load time. If either conversion fails, pass the original banks to `run_moe`.

### Checkpoints

Base tensors keep Hugging Face paths such as `model.layers.0.self_attn.q_proj.weight`. [BlockScaledTensor](loom/block_scaled_tensor.py) preserves `*_blocks` and `*_scales` keys.

- [Linear adapters](loom/checkpoint.py) use PEFT keys with prefix `base_model.model.` and suffix `lora_A.weight` or `lora_B.weight`. Select one with `adapter_slot`.
- Shared expert adapters use `loom_adapter_config.json` and `loom_adapter.safetensors`. Gate and up each share A across experts. Down shares B.
- For a full resume, use PyTorch distributed checkpointing on all ranks with `{"train": TrainingState(model, optimizer, step)}`. [TrainingState](loom/training_state.py) restores per-rank rounding cursors at the same world size. Track data position and other RNG state separately. Miles saves under `iter_XXXXXXX/loom/`.

## Testing

```bash
uv sync --extra dev
uv run pytest
uv run pytest -m 'not gpu' -n 4
LOOM_GPU=B300:2 uv run modal run modal_test.py -m gpu -n 6 --maxschedchunk=1 -q -rs
uv run ruff format
uv run ruff check
uv run ty check
```

Pytest skips unsupported hardware. Place `*_test.py` beside the implementation. Leave CPU tests unmarked. Use `@pytest.mark.gpu` with optional `count=2`, `sm=(100, 103)` or `sm_min=90`. The `peer_store` fixture checks peer access.

The [Modal runner](modal_test.py) forwards pytest arguments and shares the `loom-test-kernels` cache. Omit `-n` and `--maxschedchunk` for serial runs. Builds exclude tests and the two-layer GPT-OSS fixture.

## License

Loom is [MIT licensed](LICENSE). See [NOTICE](NOTICE) for third-party credits and test data.
