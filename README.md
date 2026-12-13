# Loom

Loom is a multi-LoRA training backend for [Spindle](https://github.com/modal-labs/spindle).

## Philosophy

- Use FSDP, EP and CP (AllGather-KV).
- Always LoRA-first. Run frozen base models at quantized precision.
- Use combined batches with masks, not padding.
- Be careful about numerics; use SR abundantly.
- Keep model architectures independent from each other.
- Focus on Blackwell performance (B200/GB200, B300/GB300).

## Train with Miles

The `loom` wheel includes [`loom_miles`](loom_miles/). Install Loom in the Miles environment on the Ray driver and workers, and put the [Miles checkout](https://github.com/radixark/miles/tree/43fc1b7e1ae493f3cb9c76a587b2394048ebd0f8) on `PYTHONPATH`.

In a Python driver, call the patch before parsing arguments and select `--train-backend loom` explicitly.

```python
import loom_miles

loom_miles.patch_miles()
```

For a two-B300 SFT smoke test, replace `/data/rollout.pt` with a file saved by Miles’ `--save-debug-rollout-data` containing 10 samples tokenized for GPT-OSS. This replays the same batch for six optimizer steps and achieves 34% MFU (BF16-relative).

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

## Run ShareGPT SFT

Run the [SFT example](examples/train.py) from a Loom checkout. It defaults to GPT-OSS-20B. Pass `--model gpt-oss-120b` to use the larger [GPT-OSS preset](loom/models/gpt_oss/checkpoint.py). Both train rank-32 LoRA adapters on attention, experts, and the output head. The [data loader](examples/sft_data.py) encodes ShareGPT conversations with the Harmony tokenizer and masks the loss to assistant replies and their end markers.

Use Python 3.13 or newer. Modal uses Python 3.14. Run `uv run modal setup` once if you need to authenticate.

```bash
uv sync
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --cp 2 --ep 2 --expert-compute mxfp4 --context-length 8192 --steps 2
```

The same two GPUs split the context and each own 16 experts per layer. Set `LOOM_GPU=GB200:2` for Grace Blackwell. On a local Blackwell host, use `uv run python -m examples.train --num-gpus 2` with the same training arguments.

| Option | What it controls |
| --- | --- |
| `--batch-tokens` | Maximum tokens across all data ranks per optimizer update, including CP alignment. Defaults to 1,048,576. Unused capacity stays empty. |
| `--microbatch-tokens` | Maximum tokens on one data rank before CP splits the pack. The default depends on activation checkpointing. It fits at least one aligned document and stays within the batch cap. |
| `--context-length` | Maximum tokens per document. Defaults to 32,768 when the batch permits. Both GPT-OSS presets support up to 131,072. |
| `--no-train-attn`, `--no-train-mlp`, `--no-train-unembed` | Disable adapters on the attention projections, expert MLPs, or output head. Leave at least one group enabled. |
| `--head-chunk-size` | Tokens per output projection. Each rank alternates forward and backward on chunks of 4,096 by default, with FP32 logits over the full vocabulary. |
| `--data` | Local ShareGPT JSON array. Omit to use the pinned dataset. |
| `--output-dir` | Save an adapter, or a distributed training checkpoint when EP or FSDP exceeds one. Modal downloads the result to this directory. |

The [packer](loom/token_file.py) keeps documents whole, resets positions, isolates attention, and masks targets across boundaries. Each data rank performs the same number of backward calls. CP peers split each pack and exchange keys and values.

### Activation checkpointing

Use `--activation-checkpointing` to select one policy for every decoder layer. Both GPT-OSS presets default to `moe_mxfp8` in training and benchmarks. In Python, use `TrainingConfig(activation_checkpointing=ActivationCheckpointing.MOE_MXFP8)` from [loom.train](loom/train.py).

| Policy | What backward recomputes | Default microbatch target |
| --- | --- | --- |
| `moe_mxfp8` | Rebuild SwiGLU from compressed gate/up values, including the LoRA updates. | 65,536 tokens per CP rank |
| `moe_bf16` | Rebuild SwiGLU from BF16 gate/up values without compression. | 49,152 tokens per CP rank |
| `layer` | Replay the entire layer, including attention, CP communication, routing, and expert projections. | 262,144 tokens per CP group |

Both MoE policies keep attention and routing state. They work with local execution, all-to-all EP, and direct peer EP. The native Blackwell MXFP8 and FP4 peer LoRA kernels also replay the down projection for router gradients. With MXFP8 saves they retain the exact packed input for that projection. Compression can change the gradients through SwiGLU. Expert weight precision is configured separately.

With CP2 the default target is 131,072 tokens per microbatch. Targets are capped at 262,144 tokens per CP group before accounting for document length and the batch cap. Setting `--microbatch-tokens` changes the budget without switching policies. Actual memory use depends on the model, hardware, and routing.

## Benchmark a fixed batch

The benchmark replays the same tokens on each step and scores every next-token target within a document. Choose `--model gpt-oss-20b`, `--model gpt-oss-120b`, or an importable `package.module:factory`. Weights default to seeded random initialization.

```bash
uv run python -m examples.prepare_data --context-length 32768 --cp 2 \
    --output .bench-data/sharegpt.npz
LOOM_GPU=B300:2 uv run modal run modal_bench.py \
    --model gpt-oss-20b --weights pretrained --token-file .bench-data/sharegpt.npz \
    --cp 2 --ep 2 --expert-compute mxfp4 --microbatch-tokens 131072 \
    --fuse-dense --head-backend combined --head-chunk-size 4096 \
    --warmup 1 --steps 2 --output result.json
```

The [generator](examples/prepare_data.py) samples lengths approximately uniformly by document from 512 through the context cap. Use the same `--cp` for generation and replay so the generator reserves enough alignment space. Keep the JSON manifest beside the token file. Without a file, `--microbatches 2 --seq-len 256,128` generates two synthetic microbatches.

Both presets adapt attention (Q, K, V, O), the expert MLPs, and the output head by default. Choose any nonempty combination with `train_attn`, `train_mlp`, and `train_unembed` in `--lora-adapters`. For example, `--lora-adapters '[{"rank":32,"train_unembed":false}]'` freezes the head. Use `--lora-rank 0` for full training.

### Metrics and traces

Training warms up on the first batch, restores the adapters and RNG state, and discards the temporary AdamW state before timing. Each step reports wall time, peak memory, token counts, and padded and unpadded MFU. [Useful model FLOPs](loom/flops.py) count forward, activation gradients, and trainable weight gradients. Whole-step MFU divides this work by elapsed time and the sum of [dense BF16 GPU peaks](loom/hardware.py), including for quantized runs.

Call `model.flop_count(batch)` to get a [FlopCount](loom/flops.py) before loading weights. Custom models must implement `flop_count(batch: FlopBatch) -> FlopCount` for MFU reporting. Omit `lora` for full training, or pass `forward_only=True` for scoring. The trainer groups documents by logical adapter configuration and sums their estimates. If a single document mixes adapter ranks or targets, the trainer still reports token counts and leaves MFU unset. Splitting that document for accounting would lose attention pairs across the split.

```python
from loom import LoRAConfig
from loom.flops import FlopBatch
from loom.models import build_model

model = build_model("gpt-oss-20b", device="meta")
batch = FlopBatch(lengths=(8192, 16384), lora=LoRAConfig(rank=32))
work = model.flop_count(batch)
print(work.forward, work.backward_activation, work.backward_weight)
```

Training captures a separate replay in `traces/rank-0000.json.gz` and one file per additional rank. Use `--no-trace` to skip it. Benchmarks opt in with `--trace-dir traces`. Open a file in [Perfetto](https://ui.perfetto.dev/).

- `--trace-activities cpu,cuda` captures both timelines. Use `cuda` for GPU activity alone.
- `--trace-stacks` adds Python call sites to CPU operator events.
- `--trace-mode phases` summarizes long steps by microbatch and optimizer phase. The default operator view labels each layer and head chunk.

## Configure a model

[Models](loom/models/) own architecture and checkpoint layout. [Layers](loom/layers/) and [kernels](loom/kernels/) provide reusable projections, attention, routed experts, and loss functions. An external [factory](loom/models/factory.py) accepts `device` and `dtype` keywords and returns an `nn.Module` with `vocab_size` and a forward pass from `[B, S]` IDs to `[B, S, V]` logits. Set `LOOM_MODEL_PACKAGE` to include its package on Modal.

[Parallelism](loom/parallelism.py) takes keyword arguments `num_gpus`, `cp`, `ep`, and `fsdp`. The CLI infers the world size from torchrun. Each degree must divide the world size. CP and EP can vary independently. There are `num_gpus // cp` data ranks. FSDP shards dense weights across `fsdp` GPUs. When FSDP exceeds EP, EP must divide FSDP and each expert is sharded across `fsdp // ep` GPUs.

With `--ep` greater than one, Loom defaults to `--ep-backend peer` for compatible local Hopper and Blackwell groups with mutual GPU access. Use `--ep-backend torch` for all-to-all. Choose expert precision independently with `--expert-compute`.

With `--fsdp` greater than one, select each direction independently.

- `--fsdp-all-gather native` (default) sends weights in their stored format. `mxfp8` compresses sharded FP32 and BF16 matrices, including frozen projections, embeddings, routers, and the output head. Rounding can change expert selection. Packed expert weights keep their original bytes.
- `--fsdp-reduce-scatter fp32` (default) reduces gradients in FP32. `mxfp8_a2a` stochastically rounds sharded matrix gradients to MXFP8, exchanges them via all-to-all, and sums them in FP32 on the owner. FSDP replica all-reduces stay in FP32.

For LoRA, keep the default FP32 reduce-scatter. FSDP reduce-scatters the sharded adapter gradients. Frozen weights have no gradients to communicate. LoRA uses FP32 masters, gradients, and AdamW moments. Full training with BF16 or FP16 parameters also keeps FP32 masters and moments.

Loom resolves these choices into [per-parameter policies](loom/parameter_policy.py) for each FSDP2 group. The benchmark reports the result under `numerics`.

For GPT-OSS, `--expert-weights` selects the format to load. `--expert-compute` accepts BF16, MXFP8, MXFP4 or NVFP4. Blackwell supports all four natively. Hopper keeps the original MXFP4 checkpoint for BF16 and MXFP4 requests, or converts it once for MXFP8 and NVFP4, then decodes one projection at a time for BF16 math. The benchmark reports the requested format, resident format and actual arithmetic separately.

### Prepare a training step

[TrainingConfig and prepare_training](loom/train.py) configure the model kernels, create the rank groups, partition the experts, set up FSDP transport, and build the optimizer. Pass the same `Parallelism` to `build_model` for rank-local checkpoint loading and to `TrainingConfig` for execution. Use one training context for the whole run. Exiting it releases peer memory.

Custom models can implement `configure_training(config)` to select kernels and `decoder_layers()` to expose blocks for FSDP and tracing. EP models declare rank-owned tensors through `expert_sharded_parameters()`. For expert FSDP, `expert_banks()` returns the modules that own those tensors.

### Multiple adapters

Pass one adapter index per document. Loom groups documents by adapter before packing. Each adapter has its own parameters and optimizer state. An adapter absent from an entire update keeps both unchanged.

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

Use `training.load_adapter(directory, adapter_slot=0)` to load a saved adapter between steps. Set `max_lora_rank` and `num_adapters` when building the model to reserve space. Each adapter can target any combination of attention, MLP and output head at any positive rank up to the limit. Multiples of 8 avoid alignment padding in the grouped BF16 kernels.

This example uses the imports, batches and training config above. It saves a new adapter, then loads it alongside a second adapter.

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

Call these methods between steps on every rank with the same arguments. `model.lora_adapters` lists the current configs, with `None` for vacant indices. Routing to a vacant index raises an error. Loading infers rank and targets from the snapshot and can replace a live adapter. Both removal and replacement clear that index's gradients and AdamW history. To resume with optimizer state, restore a `TrainingState` checkpoint with the same capacity.

The bank reserves FP32 weights for every target at maximum rank. AdamW allocates moments at that capacity when a parameter first receives a gradient. With FSDP, dynamic adapters stay outside the sharded parameter groups and use the multi-adapter gradient reducer. EP still partitions expert-specific factors. Snapshot files contain only active targets at their logical rank. Use `lora_adapters` for exact-size allocation when the configuration is fixed.

For a custom objective, call the model with `head_chunk_size` and explicit `target_ids` of shape `[B, S]` or `[B, S, K]`. The [chunked head](loom/layers/head.py) returns differentiable scores in the same shape. Use `combined` for a BF16 LoRA head with FP32 logits. The specialized `fused` backend requires a frozen head and a single target per row.

### Routed experts

[build_moe_plan](loom/layers/moe.py) chooses [MoE kernels](loom/kernels/moe/) and allocates any peer workspace once. Pass the current weights and routes to each call so that FSDP can release its gathered tensors after forward.

```python
from loom.layers import build_moe_plan, run_moe

plan = build_moe_plan(device, activation="swiglu")
try:
    output = run_moe(plan, states, expert_ids, scores, gate_up, down)
    loss_fn(output).backward()
finally:
    plan.close()
```

For `T` tokens, hidden size `H` and intermediate size `I`, supply states `[T, H]`, expert IDs and scores `[T, K]`, interleaved gate/up weights `[E, 2I, H]` and down weights `[E, H, I]`. Supply `group` for EP and `peer=MoEWorkspace(...)` for direct NVLink routing. Share a plan across sequential layers with compatible shapes. All ranks must close it after the last backward.

On a single host with mutual peer access, Hopper and Blackwell pipeline gate/up reads over NVLink. The down projection and input gradient GEMMs write directly to the source GPUs. Trainable MXFP8 master weights use a separate peer return step so they can compute FP32 weight gradients.

| Frozen expert format | Blackwell | Hopper |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| MXFP8 | MXFP8 | Decode to BF16 |
| NVFP4 or MXFP4 | FP4 forward, MXFP8 input gradients | Decode to BF16 |
| FP8 with 128×128 blocks | MXFP8 when both banks can be converted exactly, otherwise BF16 | Decode to BF16 |

For a model with 128×128 checkpoint blocks, use [FP8BlockWeight](loom/kernels/moe/fp8_block.py) with E4M3 values and FP32 or UE8M0 `weight_scale_inv`. The format is `DType.FP8_BLOCK`. For separate gate and up weights, `FP8BlockWeight.from_gate_up(gate, up)` preserves their independent scales. To use native MXFP8, call `as_native()` on both banks at load time and use the results only if both succeed. Otherwise pass the original banks to `run_moe`. This format is available through the MoE API for custom architectures.

### Checkpoints

Base tensors retain Hugging Face paths such as `model.layers.0.self_attn.q_proj.weight`. Each packed [BlockScaledTensor](loom/block_scaled_tensor.py) saves the original `*_blocks` and `*_scales` keys.

- [Adapter I/O](loom/checkpoint.py) uses PEFT files for linear adapters. Keys use the `base_model.model.` prefix and `lora_A.weight` or `lora_B.weight` suffix. Pass `adapter_slot` to export or load one adapter.
- Shared expert adapters use `loom_adapter_config.json` and `loom_adapter.safetensors`. Gate and up share A across experts. Down shares B.
- For a full resume, save and load `{"train": TrainingState(model, optimizer, step)}` with PyTorch distributed checkpointing on all ranks. [TrainingState](loom/training_state.py) includes the per-rank stochastic rounding cursors when present. Restoring those cursors requires the same world size. The caller tracks data position and other RNG state. Miles stores the training state under `iter_XXXXXXX/loom/` at every EP degree.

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

Plain `pytest` skips unsupported hardware automatically. Keep tests beside their implementation in `*_test.py`. CPU tests are unmarked. GPU tests use `@pytest.mark.gpu` with optional `count=2`, an exact list such as `sm=(100, 103)`, or an inclusive minimum such as `sm_min=90`. The `peer_store` fixture checks GPU peer access.

The [Modal test runner](modal_test.py) forwards pytest arguments to one host and shares compiled kernels through the `loom-test-kernels` volume. Omit `-n` and `--maxschedchunk` for serial execution. Tests and their reduced two-layer GPT-OSS configuration are excluded from the wheel, source distribution, and training image.
