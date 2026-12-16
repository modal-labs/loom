# Loom

Loom is a distributed LLM trainer focused on multi-LoRA for [Spindle](https://github.com/modal-labs/spindle).

## Philosophy

- Use FSDP, EP (MoonEP-style) and CP (AllGather-KV).
- Training is bitwise deterministic. Be careful with numerics, and use SR.
- Always LoRA-first. Run frozen base models at quantized precision.
- Use combined batches with masks, not padding.
- Focus on Blackwell performance (B200/GB200, B300/GB300).

## Train with the Trainer API

[`Trainer`](loom/train.py) runs one microbatch at a time and updates each adapter on its own schedule.

```python
import torch
from loom import Microbatch, Trainer, TrainingConfig
from loom.models import build_model

model = build_model(
    "gpt-oss-20b",
    device="cuda",
    dtype=torch.bfloat16,
    weights="pretrained",
    expert_weights="mxfp4",
    lora_rank=32,
)

ids = torch.randint(model.vocab_size, (4, 1024), device="cuda")
with Trainer(model, TrainingConfig(head_chunk_size=4096), lr=1e-4) as trainer:
    for _ in range(2):  # Accumulate two microbatches.
        trainer.forward_backward(Microbatch(ids))
    trainer.optim_step(max_grad_norm=1.0)
    trainer.save_adapter("adapter")
```

### Full fine-tuning

Use `lora_rank=0` with `weights="pretrained"` to update all decoder weights on [supported models](loom/models/README.md). Loom keeps FP32 master weights and AdamW moments. The vision tower and projector stay frozen.

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --lora-rank 0 --cp 2 --fsdp 2
```

BF16 is the default. On Blackwell, add `--training-precision mxfp8` or set
`TrainingConfig(training_precision=DType.MXFP8)` to run the wide decoder
projections and routed experts in MXFP8. This setting is independent of
activation checkpointing and FSDP communication.

Use `--output-dir` with `examples.train` to save a distributed training checkpoint.

### Multiple adapters

Set `num_adapters` and `max_lora_rank` to reserve space, then pass one adapter index per document. Loom groups documents by adapter and returns scores in the original order. Each adapter can step on its own schedule.

```python
import torch
from loom import LoRAConfig, Microbatch, Trainer, TrainingConfig
from loom.models import build_model

model = build_model(
    "gpt-oss-20b", weights="pretrained", expert_weights="mxfp4",
    num_adapters=2, max_lora_rank=32,
)

ids = torch.randint(model.vocab_size, (2, 1024), device="cuda")
batch = Microbatch(ids, adapter_slots=torch.tensor([0, 1], device=ids.device))
with Trainer(model, TrainingConfig(head_chunk_size=4096), lr=1e-4) as trainer:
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

The trainer allocates FP32 parameters and optimizer state for each LoRA slot. For fixed adapters, setting `lora_adapters` to a list of `LoRAConfig` allocates exact sizes.

Packed scores are zero at document boundaries and padding. Prompt scores remain available even when excluded from the loss. If a slot has nonfinite gradients, `optim_step()` discards its gradients and reports it in `skipped_slots`. Healthy slots still step. If every computed norm is nonfinite, the call raises `FloatingPointError`.

The host controls tenant access and must drain or invalidate queued requests before reusing a slot. Keep callbacks trusted because they see the entire local batch. All ranks must issue matching adapter operations.

### Image training

The [Qwen example](examples/image_sft.py) decodes one still image with Puhu and trains a rank-32 adapter on the answer and turn ending. The vision encoder and projector stay frozen.

```bash
uv run python -m examples.image_sft logo.png "Which logo is this?" "Ubuntu" --model qwen3.5-9b
```

The example accepts Qwen3.5, 3.6, 3.8 and 4 presets. Running with `torchrun --nproc-per-node=2` enables CP2 and FSDP2, plus EP2 for MoE.

For any [preset with image support](loom/models/README.md), format the prompt in your application and pass 1-D token IDs with one `encoder.image_token_id` placeholder to [`VisionEncoder`](loom/models/vision.py). Supply CPU uint8 pixels in RGB or RGBA order `[C, H, W]`.

```python
from loom import Microbatch
from loom.models.vision import VisionEncoder

encoder = VisionEncoder("inkling-2-mini", device="cuda")
ids, image = encoder.encode(prompt_ids, pixels)
batch = Microbatch(ids[None], images=(image,))
```

Pass one [`ImageFeatures`](loom/multimodal.py) per document, using `None` for text-only documents. Loom masks image targets and keeps features and positions aligned through packing, adapter sorting and CP.

### Custom losses and inputs

`forward_backward(batch, loss_fn)` calls `loss_fn(output, local_batch)` after adapter grouping and CP sharding. Return a sum over valid targets, optionally with a metrics dictionary. `local_batch` holds `target_ids` and `target_mask` (`None` selects all). The output is next-token log probabilities with a positive `head_chunk_size`, otherwise full logits.

The [chunked head](loom/layers/head.py) also accepts explicit `target_ids` shaped `[B, S]` or `[B, S, K]` and returns differentiable scores of the same shape. Standard BF16 CUDA heads write FP32 logits directly for both training and scoring. When the head has a BF16 LoRA adapter, Loom combines its update with the base weight in one vocabulary projection. Lower `head_chunk_size` to save memory without changing the microbatch.

For other input types, use `Trainer[MyBatch](model, config, forward_fn=...)`. `forward_fn(model, batch)` and `loss_fn(output, batch)` receive the original batch and own layout and normalization. Image processing stays in the architecture.

### Checkpoints

`save_adapter_async()` snapshots a single slot. Each rank calls save and wait in the same order. Pass `optimizer_state=True` on save and load to resume AdamW. Pending gradients are excluded.

```python
save = trainer.save_adapter_async("step-100", slot=0, optimizer_state=True)
trainer.forward_backward(next_batch)
trainer.optim_step(slot=0)
save.wait()  # Files are ready. Writer errors propagate to every rank.
```

One save can be outstanding. The next save, load or normal context exit waits for it. Trainer updates wait only for the relevant GPU reads. Rank zero stages the full export in host RAM, with up to 4 GiB of pinned tensor data. Prefer a fresh directory per checkpoint.

For adapter files with EP or FSDP, reserve slots with `max_lora_rank` and initialize them with `add_adapter()` or `load_adapter()`.

Base tensors keep Hugging Face paths such as `model.layers.0.self_attn.q_proj.weight`. [BlockScaledTensor](loom/block_scaled_tensor.py) preserves `*_blocks` and `*_scales` keys.

- [Linear adapters](loom/checkpoint.py) use PEFT keys with prefix `base_model.model.` and suffix `lora_A.weight` or `lora_B.weight`. Select one with `adapter_slot`.
- Shared expert adapters use `loom_adapter_config.json` and `loom_adapter.safetensors`. Gate and up each share A across experts. Down shares B.
- For a full resume, use PyTorch distributed checkpointing on all ranks with `{"train": TrainingState(model, optimizer, step)}`. [TrainingState](loom/training_state.py) restores per-rank rounding cursors at the same world size. Track data position and other RNG state separately. Miles saves under `iter_XXXXXXX/loom/`.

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

Policy losses with one optimizer step per rollout skip the actor's separate scoring pass, as Miles does for Megatron. Pass `--no-skip-actor-forward-only` to keep it and its `rollout/log_probs` metrics.

With `--use-dynamic-batch-size` and expert parallelism, use the largest `--max-tokens-per-gpu` that fits. Small microbatches leave the GPUs waiting on kernel launches, and Loom warns below 16,384. GPT-OSS-20B on two B300s (CP2 EP2, MXFP4 experts, 8,192-token documents):

| Tokens per GPU per microbatch | Peak GiB/GPU | MFU | Tokens/s/GPU |
| ---: | ---: | ---: | ---: |
| 4,096 | 23.2 | 8.90% | 11,606 |
| 8,192 | 29.9 | 17.60% | 22,940 |
| 16,384 | 43.1 | 29.74% | 38,761 |
| 32,768 | 69.6 | 35.29% | 46,002 |
| 65,536 | 122.6 | 37.85% | 49,327 |

See the [standalone Trainer measurements with MoE CUDA graphs](#moe-cuda-graphs) for the same document lengths and parallelism.

## Run ShareGPT SFT

The [SFT example](examples/train.py) trains rank-32 LoRA on `gpt-oss-20b` by default. The [data loader](examples/sft_data.py) uses each model’s chat template and supervises assistant replies and their end markers. [See all supported models](loom/models/).

Use Python 3.13+ (3.14 on Modal). From a Loom checkout, run `uv run modal setup` once if needed.

```bash
uv sync
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --cp 2 --ep 2 --expert-compute mxfp4 --context-length 8192 --steps 2
```

Each GPU gets half the tokens and owns 16 experts per GPT-OSS-20B layer. Loom balances routed work across both GPUs. For Grace Blackwell, set `LOOM_GPU=GB200:2`. On local Blackwell GPUs, pass the same flags to `uv run python -m examples.train --num-gpus 2`.

## Benchmark a fixed batch

The benchmark replays one batch and scores every next token within each document. Set `--model` to a training preset or `package.module:factory`. Weights default to seeded random initialization. Frozen quantized presets require `--weights pretrained` and LoRA.

```bash
uv run python -m examples.prepare_data --context-length 32768 --cp 2 \
    --output .bench-data/sharegpt.npz
LOOM_GPU=B300:2 uv run modal run modal_bench.py \
    --model gpt-oss-20b --weights pretrained --token-file .bench-data/sharegpt.npz \
    --cp 2 --ep 2 --expert-compute mxfp4 --microbatch-tokens 131072 \
    --head-chunk-size 4096 \
    --warmup 1 --steps 2 --output result.json
```

Set `LOOM_GPU=GB200:16` to benchmark on four hosts sharing one NVLink fabric. For offline runs, set `LOOM_HF_VOLUME` to a Modal Volume containing a Hugging Face Hub cache at its root. Loom mounts it read-only and requests 320 GiB of host RAM per full GB200 or B300 node.

The [generator](examples/prepare_data.py) samples lengths roughly uniformly from 512 to the context cap. Match `--model` and `--cp` for generation and replay, and keep the JSON manifest beside the token file. For synthetic data, omit the file and use `--microbatches 2 --seq-len 256,128`.

Set `train_attn`, `train_mlp` and `train_unembed` in `--lora-adapters` to select targets. For example, `--lora-adapters '[{"rank":32,"train_unembed":false}]'` freezes the head.

### MoE CUDA graphs

Loom replays the routed experts in the [shared MoE layer](loom/layers/moe.py) by default up to **16,384 tokens per GPU**. Set `--moe-cuda-graph-max-tokens` in the benchmark or SFT example, or `TrainingConfig(moe_cuda_graph_max_tokens=...)` in Python. Set it to `0` to disable capture, for example on short runs.

Replay requires the native Trainer on Blackwell, one fixed LoRA, `preact_mxfp8`, matching CP and peer EP groups, and FSDP1. The experts can be frozen or adapted. Dense models, multi-LoRA, custom training forwards, scoring and microbatches above the limit run eagerly.

The first eligible training microbatch runs eagerly to discover the expert calls. Loom then captures forward and backward in one memory pool at 1,024-token intervals, ending exactly at the smaller of the configured limit and the per-GPU peer workspace. Expert calls must stay in the same order. Restoring a training checkpoint or replacing the peer workspace clears the graphs.

Document counts, lengths and routing decisions can vary. Attention, routers and shared experts stay eager. Only routed experts pad to the next graph size. Padding costs compute but stays out of route placement and stochastic rounding counters. Two LoRA weight gradients use the original token count to preserve BF16 reduction order.

We measured pretrained GPT-OSS-20B on Modal with PyTorch 2.15.0+cu132, CP2 EP2, MXFP4 experts, rank-32 LoRA and 16 synthetic 8,192-token documents per optimizer step. The benefit depends on how much time the GPU spends waiting for CPU launches.

| GPUs | Tokens/GPU | MoE execution | Peak allocated GiB/GPU | MFU | Tokens/s/GPU | Eager tokens/s/GPU |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2× B300 | 4,096 | Graph | 27.2 | 21.52% | 28,051 | 13,816 |
| 2× B300 | 8,192 | Graph | 31.0 | 28.44% | 37,066 | 26,644 |
| 2× B300 | 16,384 | Graph | 38.7 | 33.12% | 43,161 | 40,466 |
| 2× B300 | 32,768 | Eager fallback | 76.8 | 36.78% | 47,937 | 47,601 |
| 2× B300 | 65,536 | Eager fallback | 129.4 | 38.52% | 50,204 | 50,272 |
| 2× GB200 | 4,096 | Graph | 27.2 | 17.50% | 25,341 | 11,050 |
| 2× GB200 | 8,192 | Graph | 31.0 | 25.24% | 36,556 | 21,931 |
| 2× GB200 | 16,384 | Graph | 38.7 | 29.84% | 43,209 | 36,305 |
| 2× GB200 | 32,768 | Eager fallback | 76.8 | 33.06% | 47,878 | 48,036 |
| 2× GB200 | 65,536 | Eager fallback | 129.4 | 35.54% | 51,465 | 51,558 |

Each comparison used the same GPUs, weights, optimizer state and rounding cursor. We interleaved execution modes and averaged four warmed optimizer steps per mode through 16,384 tokens and two per mode above it. All 16 graph sizes stayed resident, including during eager comparisons. Capturing them added 11.6 seconds on B300 and 11.9 seconds on GB200 after warmup. After capture, PyTorch reserved 34.4 GiB on rank 0 on both systems, including the model. Peak allocated memory excludes unused reserved blocks.

## Configuration

Models define architecture and checkpoint layout using shared [layers](loom/layers/) and [kernels](loom/kernels/). A custom [factory](loom/models/factory.py) accepts `device` and `dtype` and returns an `nn.Module` with `vocab_size`. Its forward pass maps `[B, S]` IDs to `[B, S, V]` logits. Set `LOOM_MODEL_PACKAGE` to include the package on Modal.

[Parallelism](loom/parallelism.py) takes `num_gpus`, `cp`, `ep` and `fsdp` as keywords. Each degree must divide `num_gpus`. CP and EP are independent. There are `num_gpus // cp` data ranks and `fsdp` dense weight shards. When `fsdp > ep`, `ep` must divide `fsdp` and each expert spans `fsdp // ep` GPUs.

The [packer](loom/token_file.py) keeps documents whole, resets positions and masks attention and loss across boundaries. Data ranks run equal numbers of backward passes. CP peers exchange keys and values.

For EP groups with mutual GPU access, Loom defaults to `--ep-backend peer`. Across hosts this requires a single verified NVLink fabric. Use `--ep-backend torch` for all-to-all.

Both transports use a [MoonEP-style planner](loom/kernels/moe/placement.py). It balances expert assignments across ranks without dropping routes or requiring a capacity factor. Temporary replicas send gradients back to the original owners.

With `--fsdp` greater than one, configure each direction independently.

- `--fsdp-all-gather native` (default) preserves stored formats. `mxfp8` compresses sharded FP32 and BF16 matrices, including frozen weights. Rounding can change routing. Packed experts stay intact.
- `--fsdp-reduce-scatter fp32` is the default and recommended for LoRA. `mxfp8_a2a` uses stochastic rounding, MXFP8 all-to-all and FP32 accumulation. Replica all-reduces stay in FP32.

LoRA and full fine-tuning keep FP32 masters and AdamW moments. LoRA gradients also use FP32.

Benchmarks report the resolved [per-parameter policies](loom/parameter_policy.py) under `numerics`.

Loom selects expert kernels from the GPU and weight format when preparing the model. GPT-OSS and Qwen3 automatically fuse compatible frozen BF16 attention and normalization layers on CUDA.

For GPT-OSS LoRA, `--expert-weights` selects the resident weight format (MXFP4 by default). `--expert-compute` selects BF16, MXFP8, MXFP4 or NVFP4. Blackwell runs all four natively. Hopper decodes quantized experts to BF16. Benchmarks report requested precision, storage and compute separately.

Custom models select kernels via `configure_training(config)` and expose blocks via `decoder_layers()`. EP uses `expert_sharded_parameters()` for ownership and `expert_banks()` for expert FSDP.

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

### Mixture of experts

There is a shared MoE runner: [`build_moe_plan`](loom/layers/moe.py) selects [kernels](loom/kernels/moe/) and sets up reusable communication buffers. Pass weights to `run_moe` each time so FSDP can release them after forward.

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

## Testing

```bash
uv sync --extra dev
uv run pytest
uv run pytest -m 'not gpu' -n 4
LOOM_GPU=B300:2 uv run modal run modal_test.py --shards 4 -m gpu -n 6 --maxschedchunk=1 -q -rs
uv run ruff format
uv run ruff check
uv run ty check
```

Pytest skips unsupported hardware. Place `*_test.py` beside the implementation. Leave CPU tests unmarked. Use `@pytest.mark.gpu` with optional `count=2`, `sm=(100, 103)` or `sm_min=90`. The `peer_store` fixture checks peer access.

Local pytest-xdist workers share GPUs by default. Pytest queues shared tests before dedicated tests, sorting each group by increasing GPU count. Single-GPU tests should use `device="cuda"` to follow the assigned device. Multi-GPU tests use devices in local rank order. For NCCL, peer-memory or persistent kernels, request exclusive access with `@pytest.mark.gpu(dedicated=True)` or `@pytest.mark.gpu(count=2, dedicated=True)`.

The [Modal runner](modal_test.py) defaults to one shard. Each shard requests its own `LOOM_GPU` allocation and runs the forwarded pytest arguments. The example above can use eight GPUs. Shards take turns picking tests from the sorted collection. The runner checks that all shards collected the same list and reports the slowest pytest time. GPU CI uses two `H200:2` shards and four `B300:2` shards. For a serial run, omit `--shards`, `-n` and `--maxschedchunk`.

The runner shares the `loom-test-kernels` cache with `modal_bench.py` and `modal_train.py`. Compiled objects are keyed by CPU features and GPU architecture. Each shard publishes a separate TileLang snapshot. Triton tuning results can be reused across CPU feature sets.

## License

Loom is [MIT licensed](LICENSE). See [NOTICE](NOTICE) for third-party credits and test data.
