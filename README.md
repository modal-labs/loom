# Loom

Loom is a fast, lightweight training engine for LLM post-training.

It supports supervised fine-tuning and reinforcement learning for large MoE models. Loom is designed around efficient multi-LoRA, native precision, bitwise determinism, and batch invariance. It's simple and fast from experiment to production.

<p align="center">
  <a href=".github/assets/loom-training-performance-mfu.png" title="View the full chart with model FLOP utilization (MFU)">
    <img src=".github/assets/loom-training-performance.png" width="800" alt="Loom achieved 1.26× to 10.31× Megatron’s throughput per GPU across 11 LoRA and full fine-tuning benchmarks. Peak memory varied by model.">
  </a><br>
  <sup><em>Performance comparison of Loom with Megatron. See the <a href="loom/models/README.md">models page</a> for a full list of supported models.</em></sup>
</p>

## Design principles

- Only support FSDP, EP (MoonEP-style) and CP (AllGather-KV).
- Training is bitwise deterministic, batch-invariant, and KL0-friendly. Use stochastic rounding.
- Always LoRA-first. Run frozen base models at native precision.
- Kernels should be fast by default, and unnecessary options should be removed.
- Focus on Blackwell performance (B200/GB200, B300/GB300).

## Getting started

[`loom.Trainer`](loom/train.py) runs microbatches and updates each adapter on its own schedule. This code snippet trains a rank-32 LoRA on GPT-OSS-20B with supervised fine tuning.

```python
import torch
from loom import Microbatch, Trainer
from loom.models import build_model

model = build_model(
    "gpt-oss-20b",
    weights="pretrained",
    lora_rank=32,
)

ids = torch.randint(model.vocab_size, (4, 1024), device="cuda")
with Trainer(model) as trainer:
    for _ in range(2):  # Accumulate two microbatches.
        trainer.forward_backward(Microbatch(ids))
    trainer.optim_step(lr=1e-4, max_grad_norm=1.0)
    trainer.save_adapter("adapter")
```

> [!NOTE]
> If you're looking for something higher-level: try [Spindle](https://github.com/modal-labs/spindle), a full training solution that combines Loom and SGLang for distributed reinforcement learning.

### Supported models

Please see the [models page](loom/models/README.md) for a list of supported models and recommended training configuration.

Unlike other libraries, tuning Loom is very simple! Usually Loom gets good out-of-the-box performance with full EP, CP, and FSDP. The `modal_bench.py` script allows you to benchmark a training step at a given context length / microbatch size and inspect Perfetto traces. Then, you can set additional options like `--activation-checkpointing` and `--offload-optimizer-state` to save memory as needed.

All models and configurations run with **full bitwise determinism**, **batch invariance (KL0)**, and **balanced expert routing**. We do not support any configs that intentionally lead to non-determinism or data-dependent memory usage.

### Using Loom with RL libraries

Loom is the native and best-supported backend for [Spindle](https://github.com/modal-labs/spindle), an open-source Tinker-compatible API that you can self host.

We've measured that Loom's multi-LoRA engine can run [up to 10x faster than Megatron-Core](https://github.com/modal-labs/loom/blob/main/.github/assets/loom-training-performance-mfu.png) with one active adapter.

There is also [`loom_miles`](loom_miles/README.md), a native integration with the [Miles](https://miles.radixark.com/docs) RL framework.

## Advanced features

### Full fine-tuning

For [supported models](loom/models/README.md), set `lora_rank=0` to fine-tune all trainable parameters of the language model.

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --lora-rank 0 --cp 2 --fsdp 2
```

BF16 is the default. On Blackwell, use `--training-precision mxfp8` or `TrainingConfig(training_precision=DType.MXFP8)` for wide decoder projections and routed experts. Loom packs weights directly from the FP32 masters and reuses them for forward and backward. FSDP and ZeRO-1 must preserve complete 32×32 tiles. If no axis splits evenly, Loom reports the weight shape and sharding degrees at startup.

We trained Qwen3.6-35B-A3B for 100 RL steps on MiMo coding tasks with [Spindle](https://github.com/modal-labs/spindle). Across the last three checkpoints (steps 90, 95, and 100), pass@1 on SWE-Bench Pro V2 Hard51 averaged **38.9% with full fine-tuning** and **33.0% with LoRA**. The base model scored 33.3%.

<p align="center">
  <img src=".github/assets/qwen-rl-100-steps.png" width="840" alt="Over 100 RL steps, the 10-step training pass rate rose from 37.5% to 52.5% for full fine-tuning and from 38.3% to 42.0% for LoRA. Hard51 pass@1 averaged 38.9% and 33.0% over the final three checkpoints. Sampler-to-trainer KL averaged 0.00424 and 0.00365 nats per generated token over the final ten steps."><br>
  <sup><em>Every five steps, we ran four attempts per Hard51 task. Faint lines show raw values.</em></sup>
</p>

Full fine-tuning support is still early on, and it isn't as feature-complete as LoRA yet. However, Loom's kernels are much faster on some long-context workloads. With 64k-token sequences on 32 GB200s, Loom fine-tunes GLM-5.3-Flash at [7.73× Megatron-Core's throughput](https://github.com/modal-labs/loom/pull/194).

### Multiple LoRA adapters

Set `num_adapters` and `max_lora_rank` to reserve space, then pass one adapter index per document. Each adapter can step on its own schedule.

```python
import torch
from loom import LoRAConfig, Microbatch, Trainer
from loom.models import build_model

model = build_model(
    "gpt-oss-20b", weights="pretrained",
    num_adapters=2, max_lora_rank=32,
)

ids = torch.randint(model.vocab_size, (2, 1024), device="cuda")
batch = Microbatch(ids, adapter_slots=torch.tensor([0, 1], device=ids.device))
with Trainer(model, lr=1e-4) as trainer:
    trainer.add_adapter(slot=0, config=LoRAConfig(rank=16), seed=42)
    trainer.forward_backward(Microbatch(ids))
    trainer.optim_step(slot=0)
    trainer.save_adapter(slot=0, directory="adapter-16")
    trainer.remove_adapter(slot=0)
    trainer.add_adapter(slot=0, config=LoRAConfig(rank=8, train_mlp=False), seed=27)
    trainer.load_adapter(slot=1, directory="adapter-16")
    trainer.forward_backward(batch)
    trainer.optim_step()
```

Loom runs fused, CUDA-graphable, batch invariant multi-LoRA kernels.

The trainer allocates FP32 parameters and optimizer state for each LoRA slot. For fixed adapters, setting `lora_adapters` to a list of `LoRAConfig` allocates exact sizes.

To limit which layers can get adapter weights, use `max_lora_config` in place of `max_lora_rank`. For example, `max_lora_config=LoRAConfig(rank=32, train_mlp=False)` reserves space for attention and the output head only.

### Image training

Training vision-language models is supported. The [Qwen example](examples/image_sft.py) decodes one still image and trains a rank-32 adapter on the answer and turn ending. The vision encoder stays frozen.

```bash
uv run python -m examples.image_sft logo.png "Which logo is this?" "Ubuntu" --model qwen3.5-9b
```

Running with `torchrun --nproc-per-node=2` enables CP2 and FSDP2, plus EP2 for MoE.

For any [preset with image support](loom/models/README.md), format the prompt in your application and pass 1-D token IDs with one `encoder.image_token_id` placeholder to [`VisionEncoder`](loom/models/vision.py). Supply CPU uint8 pixels in RGB or RGBA order `[C, H, W]`.

```python
from loom import Microbatch
from loom.models.vision import VisionEncoder

encoder = VisionEncoder("inkling-2-mini", device="cuda")
ids, image = encoder.encode(prompt_ids, pixels)
batch = Microbatch(ids[None], images=(image,))
```

Pass one [`ImageFeatures`](loom/multimodal.py) per document, using `None` for text-only documents.

### Targets and custom losses

With input `[10, 20, 30]`, Loom predicts `20` after `10` and `30` after `10, 20`. To also score `40` after the full sequence, give each position an explicit target.

```python
batch = Microbatch(
    input_ids=torch.tensor([[10, 20, 30]], device="cuda"),
    target_ids=torch.tensor([[20, 30, 40]], device="cuda"),
)
result = trainer.forward(batch)
# result.logprobs[0, 2] is the log probability of 40.
```

Use `[B, S]` targets for one token per position or `[B, S, K]` for K candidates. Set missing targets to `loom.IGNORE_INDEX`. They score zero. To score a target without training on it, set its `loss_mask` entry to `False`.

`forward` and `forward_backward` both return a [`MicrobatchResult`](loom/loss.py) in input order. Only `forward_backward` accumulates gradients. Both accept a custom loss that returns a sum for each [`LossChunk`](loom/loss.py).

```python
from loom import LossChunk

weights = torch.tensor([[1.0, 0.5, 2.0]], device="cuda")

def weighted_ce(chunk: LossChunk):
    losses = -chunk.gather(weights) * chunk.logprobs
    return losses.masked_fill(~chunk.mask, 0).sum()

result = trainer.forward_backward(batch, chunk_loss_fn=weighted_ce)
```

The prediction for `40` gets twice the weight of the prediction for `20`. `chunk.gather(weights)` keeps each weight paired with its target, even when Loom splits or reorders the batch.

### Checkpoints

`save_adapter_async()` snapshots a single adapter slot. Each rank calls save and wait in the same order.

```python
save = trainer.save_adapter_async("step-100", slot=0, optimizer_state=True)
trainer.forward_backward(next_batch)
trainer.optim_step(slot=0)
save.wait()  # Files are ready. Writer errors propagate to every rank.
```

For an in-memory checkpoint, capture a detached CPU `LoRASnapshot`. It contains the native config, weights at the active rank in global expert order, and optional per-parameter Adam state. The B factors retain Loom's live `alpha / rank` scaling for exact replay.

```python
# Single process, with two slots reserved.
snapshot = trainer.capture_adapter(slot=0, optimizer_state=True)
assert snapshot is not None
trainer.restore_adapter(snapshot, slot=1)
```

In distributed training, all ranks call capture and only rank zero receives the snapshot. Supply the same complete snapshot on every rank when calling restore. Loom validates it before replacing the slot and clearing its pending gradients. A weights-only snapshot starts fresh Adam state.

## Benchmarking

Loom's benchmark replays one batch, with microbatch packing and uniform random document sizes up to the context length.

```bash
uv run python -m examples.prepare_data --context-length 32768 --cp 2 \
    --output .bench-data/sharegpt.npz

LOOM_GPU=B300:2 uv run modal run modal_bench.py \
    --model gpt-oss-20b --weights pretrained --token-file .bench-data/sharegpt.npz \
    --cp 2 --ep 2 --microbatch-tokens 131072 --output result.json
```

Set `LOOM_GPU=GB200:16` to benchmark on four hosts sharing one NVLink fabric. For offline runs, set `LOOM_HF_VOLUME` to a Modal Volume containing a Hugging Face Hub cache at its root. Loom mounts it read-only and requests 320 GiB of host RAM per full GB200 or B300 node.

Set `train_attn`, `train_mlp` and `train_unembed` in `--lora-adapters` to select targets. For example, `--lora-adapters '[{"rank":32,"train_unembed":false}]'` freezes the head. `attn_targets` narrows attention to the named projections, such as `["wq_a","wkv","wo_b"]` for Tinker's DeepSeek V4.1 layout.

### MoE CUDA graphs

Loom replays routed experts on Hopper and Blackwell for LoRA and full fine-tuning. At startup, the trainer runs a short dummy step and captures graphs in 1,024-token increments. Each microbatch uses the smallest bucket that fits all tokens in its EP group.

The last bucket ends at the configured graph limit set by `--moe-cuda-graph-max-tokens` (default 16,384), and larger microbatches run eagerly. Set it to `0` to disable replay.

We measured GPT-OSS-20B on Modal with CP2 EP2, MXFP4 expert weights and MXFP8 activations (W4A8), rank-32 LoRA and sixteen 8,192-token documents per step.

| GPUs | Tokens/GPU | MoE | Peak HBM (GiB) | MFU | Tokens/s/GPU | Eager tokens/s/GPU |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2× B300 | 4,096 | Graph | 23.0 / 26.2 | 27.64% | 36,028 | 29,904 |
| 2× B300 | 8,192 | Graph | 30.0 / 34.8 | 32.09% | 41,827 | 41,902 |
| 2× B300 | 16,384 | Graph | 43.8 / 50.2 | 36.06% | 46,998 | 48,545 |
| 2× B300 | 32,768 | Eager | 67.1 / 78.9 | 39.05% | 50,894 | 50,977 |
| 2× B300 | 65,536 | Eager | 118.5 / 134.9 | 40.95% | 53,378 | 53,412 |
| 2× GB200 | 4,096 | Graph | 23.0 / 26.0 | 18.61% | 26,949 | 14,331 |
| 2× GB200 | 8,192 | Graph | 30.0 / 34.5 | 27.71% | 40,129 | 27,162 |
| 2× GB200 | 16,384 | Graph | 43.8 / 49.0 | 32.57% | 47,169 | 43,076 |
| 2× GB200 | 32,768 | Eager | 67.1 / 75.6 | 35.14% | 50,893 | 51,549 |
| 2× GB200 | 65,536 | Eager | 118.5 / 134.8 | 37.59% | 54,442 | 54,148 |

Both modes used the same host and training state with graphs resident. We pinned each rank to four CPU cores local to its GPU. Peak HBM shows allocated / reserved memory per GPU.

## Configuration

### Parallelism

Loom only implements three kinds of parallelism: `cp`, `ep`, and `fsdp`. This minimal design is inspired by other recent LLM training frameworks (see [Lequn Chen's talk](https://le.qun.ch/en/blog/2026/12/10/lotus-2611-agentsys/#slide-34-minimal-by-construction)).

EP requires mutual GPU peer access within each group. On two separate eight-GPU hosts, use `--ep 8 --fsdp 16` to keep routing within each host and shard expert weights across hosts. EP also uses a [MoonEP-style planner](loom/kernels/moe/peer/placement.py) to balance expert assignments across ranks without requiring a capacity factor.

For full fine-tuning, Loom automatically shards optimizer state across FSDP replicas (ZeRO-1). On two eight-GPU hosts, `--ep 8 --fsdp 8` shards FP32 master weights and optimizer state across both hosts while keeping compute weights local to each host.

FSDP and ZeRO-1 reduce gradients in FP32 by default. With `--fsdp-reduce-scatter bf16_a2a`, Loom stochastically rounds matrix gradients to BF16 for all-to-all exchange and sums them in FP32.

### Activation checkpointing

`--activation-checkpointing` applies to every decoder layer. Training and benchmarks default to `preact_mxfp8` ([`ActivationCheckpointing.PREACT_MXFP8`](loom/train.py)).

| Policy | What backward recomputes |
| --- | --- |
| `preact_mxfp8` | SwiGLU from MXFP8 gate/up values, including LoRA updates |
| `preact_bf16` | SwiGLU from uncompressed BF16 gate/up values |
| `layer` | Entire layer, including attention, CP communication and MoE |
| `layer_offload` | Same replay as `layer`, with inputs saved in pinned host memory |

`layer_offload` trades host memory and two transfers per saved input for lower GPU memory use. Attention residual block boundaries stay on the GPU.

Both `preact_*` policies save routing decisions. MoE CUDA graphs share one layer's buffers. Each forward copies the activations needed for backward out of the graph pool. Backward restores them without repeating the expert forward.

MXFP8 compression can change SwiGLU gradients. On Blackwell, MXFP8 and FP4 peer LoRA kernels replay the down projection for router gradients. With MXFP8 saves, they retain its exact packed input.

### Optimizer state

Full fine-tuning and LoRA both accumulate parameter gradients in FP32, including when using compressed gradient communication.

Import `AdamWConfig` and `MuonAdamWConfig` from `loom.optimizer`.

`AdamWConfig()` uses FP32 moments by default. For full fine-tuning, set `TrainingConfig(optimizer=AdamWConfig(moment_dtype=DType.BF16))` or `--optimizer-moment-dtype bf16` to stochastically round both moments after each FP32 update.

For full fine-tuning, `TrainingConfig(optimizer=MuonAdamWConfig())` or `--optimizer muon` applies Muon to hidden linear and expert projections and AdamW to the remaining weights, including embeddings and the output head. Both share one learning rate. Muon uses five [Polar Express](https://arxiv.org/abs/2505.16932) iterations per matrix, scales the update to match AdamW's RMS and keeps one FP32 momentum buffer.

For ZeRO-1 and single-axis FSDP, Muon assigns each split matrix to one rank. Two BF16 all-to-alls assemble its direction and return the update slices. FP32 masters and momentum stay on their original shards. Muon uses CUDA graphs for local matrix math and runs communication outside capture.

`--offload-optimizer-state [amount]` keeps a fraction of master weights and optimizer state on pinned host memory between steps. This works with LoRA as well, which only offloads optimizer state.

### Mixture of experts

Loom balances routed experts across GPUs and overlaps communication with computation. The [MoE API](loom/layers/moe.py) supports both local and expert-parallel execution.

| Frozen expert format | Blackwell | Hopper |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| MXFP8 | MXFP8 | Decode to BF16 |
| NVFP4 | NVFP4 activations, MXFP8 input gradients | Decode to BF16 |
| MXFP4 | MXFP4 or MXFP8 activations, MXFP8 input gradients | Decode to BF16 |
| FP8 Block (128x128) | MXFP8 if both banks convert exactly, otherwise BF16 | Decode to BF16 |

### Metrics and traces

SFT restores training state after warmup. Each step reports wall time, peak memory, token counts and MFU with and without padding. MFU measures [model FLOPs](loom/flops.py) per second against the GPUs’ combined [dense BF16 peak](loom/hardware.py), even for quantized runs.

Custom models must implement [`flop_count(batch: FlopBatch) -> FlopCount`](loom/flops.py). Use `device="meta"` to estimate work before loading weights. Omit `lora` for full training or set `forward_only=True` for scoring.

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

### Pretraining

Loom supports pretraining with the same parallelism options and kernels as full fine-tuning, plus expert load balancing and Muon optimizer integration. See the [example of pretraining a small MoE from scratch](examples/pretrain.py) on toy data.

```bash
uv run python -m examples.pretrain
uv run torchrun --standalone --nproc-per-node=2 -m examples.pretrain --ep 2
```

To enable expert load balancing for a model with trainable [`SigmoidRouter`](loom/layers/router.py) layers, set [`expert_balance`](loom/load_balancing.py) in `TrainingConfig`. Quantile Balancing learns a bias for expert selection without an auxiliary loss. Mixture weights use the original sigmoid scores.

```python
from loom import TrainingConfig
from loom.load_balancing import ExpertBalanceConfig

config = TrainingConfig(expert_balance=ExpertBalanceConfig.quantile_balancing(gain=0.5))
```

During full training, `trainer.forward_backward()` collects routing statistics. Masked prompts count toward load, and padding is excluded. After a successful update, `trainer.optim_step()` moves each bias toward the estimated threshold for selecting that expert on `top_k / experts` of inputs. The default `gain=1.0` takes the full update. The example uses `0.5` to move halfway each step. The `expert_counts` metric reports global assignments before dispatch, one row per router.

## Testing

```bash
uv sync --extra dev
uv run pytest
uv run pytest -m 'not gpu' -n 4
LOOM_GPU=B300:4 uv run modal run modal_test.py --shards 2 -m gpu -n 6 --maxschedchunk=1 -rs
uv run ruff format
uv run ruff check
uv run ty check
```

Place `*_test.py` beside the implementation. Leave CPU tests unmarked. Mark GPU tests with `@pytest.mark.gpu` and specify hardware requirements as needed, e.g. `count=2`, `sm=(100, 103)` or `sm_min=90`. Pytest skips tests on unsupported hardware.

The [Modal runner](modal_test.py) distributes tests round-robin across hosts (`--shards`, default 1). Each host requests its own `LOOM_GPU` allocation and runs `-n` pytest workers. See the [GPU CI workflow](.github/workflows/gpu.yml) for current allocations and shard counts. For a serial run, omit `--shards`, `-n` and `--maxschedchunk`.

## License

Loom is [MIT licensed](LICENSE). See [NOTICE](NOTICE) for third-party credits and test data.
