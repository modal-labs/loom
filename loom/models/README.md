# Supported models

Pass a preset to `--model` or [`build_model`](factory.py). The SFT example
defaults to `gpt-oss-20b`. Context is the preset's maximum sequence length in tokens.
See [LoRA performance](#lora-performance) for measured GPU configurations.
LoRA adapts attention, MLP / experts and the output head by default.

To use a local snapshot, call `build_model("qwen3.5-4b", weights="pretrained", directory="/models/qwen3.5-4b")`.
Supply the files for the matching preset. Loom reads them locally and records
the directory as the adapter's base model. Omit `directory` to use the pinned
Hugging Face revision.

| Architecture | Presets | Context | Multimodal | Full fine-tuning |
| --- | --- | ---: | --- | :--- |
| [GPT-OSS](gpt_oss/) | `gpt-oss-20b`, `gpt-oss-120b` | 131,072 | Text | ✔️ |
| [Qwen3](qwen3/) | `qwen3-{4b,8b}`, `qwen3-{4b,8b}-fp8` | 40,960 | Text | ✔️ (non-FP8) |
| [Qwen3.5 dense](qwen3_5/) | `qwen3.5-{0.8b,2b,4b,9b,27b}`<br>`qwen3.5-{0.8b,2b,4b,9b}-base`<br>`qwen3.6-27b`, `qwen3.8-27b` | 262,144 | Text, Image | ✔️ |
| [Qwen3.5 MoE](qwen3_5/) | `qwen3.5-{35b-a3b,122b-a10b,397b-a17b}`<br>`qwen3.5-35b-a3b-base`<br>`qwen3.6-35b-a3b` | 262,144 | Text, Image | ✔️ |
| [Qwen4 MoE](qwen4/) | `qwen4-35b-a3b` | 1,048,576 | Text, Image | ✔️ |
| [Inkling 2](inkling2/) | `inkling-2-{mini,mini-base,small}` | 1,048,576 | Text, Image |  |
| [DeepSeek V4.1 Flash](deepseek_v41/) | `deepseek-v4.1-flash{,-1017,-1214}` | 1,048,576 | Text, Image |  |
| [Kimi K2.6 NVFP4](kimi_k2/) | `kimi-k2.6-nvfp4` | 262,144 | Text, Image |  |
| [Kimi K3](kimi_k3/) | `kimi-k3`, `kimi-k3.1-pro` | 1,048,576 | Text, Image |  |
| [GLM-5.3](glm5/) | `glm-5.3` | 1,048,576 | Text |  |
| [GLM-5.3-Flash](glm5/) | `glm-5.3-flash` | 1,048,576 | Text, Image | ✔️ |
| [GLM-5.4](glm5/) | `glm-5.4`, `glm-5.4-mxfp8` | 1,048,576 | Text, Image |  |
| [Mistral 5](mistral5/) | `mistral-5-{nano,flash}-preview` | 1,048,576 | Text, Image |  |
| [Muse Glimmer 1.5](muse_glimmer/) | `muse-glimmer-1.5` | 1,048,576 | Text, Image | ✔️ |

On supported models, use `--lora-rank 0` for full fine-tuning with AdamW.
On Blackwell, add `--training-precision mxfp8` to use MXFP8 with stochastic rounding.

**Context parallelism (CP)** splits each document into mirrored chunks. Loom
pads to a multiple of twice the CP degree and gives each rank an early and a
late chunk (zigzag).

**Expert parallelism (EP)** shards routed experts across GPUs with mutual
peer access. The [MoonEP-style planner](../kernels/moe/peer/placement.py) balances
expert assignments so routing skew doesn't increase saved preactivation memory.

## LoRA performance

These [fixed-batch benchmarks](../../README.md#benchmark-a-fixed-batch) use
rank-32 LoRA and 1 million input tokens per step. Timing includes forward,
backward and AdamW after warmup. MFU counts unpadded model FLOPs against
dense BF16 peak.

The Peak HBM column reports the highest `torch.cuda.max_memory_allocated()`
and `torch.cuda.max_memory_reserved()` across GPUs, in that order.
Reserved memory includes CUDA graph pools.

“Batch” means microbatch size, which bounds the maximum context length
supported by the trainer.

### Saved preactivations

These runs use `--activation-checkpointing preact_mxfp8` (default), which saves
attention data and MoE/MLP intermediates to avoid recompute.

| Model | GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [GPT-OSS-20B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 114.5 / 130.8 | 40.20% | 42,447 |
| [GPT-OSS-120B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 199.2 / 219.0 | 37.67% | 27,481 |
| [Qwen3-4B](qwen3/) | 1× B300 | — | 64K / 32K | 167.7 / 168.9 | 45.03% | 28,248 |
| [Qwen3-4B FP8](qwen3/) | 1× B300 | — | 64K / 32K | 164.3 / 165.5 | 44.55% | 27,946 |
| [Qwen3-8B](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 219.9 / 224.6 | 44.94% | 20,160 |
| [Qwen3-8B FP8](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 216.3 / 220.9 | 44.68% | 20,042 |
| [Qwen3.5-4B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 105.2 / 109.5 | 35.12% | 30,253 |
| [Qwen3.5-35B-A3B](qwen3_5/) | 2× B300 | CP2 EP2 FSDP2 | 64K / 64K | 162.3 / 168.0 | 25.21% | 24,197 |
| [Qwen3.8-27B](qwen3_5/) | 4× B300 | CP4 FSDP4 | 64K / 64K | 176.7 / 183.1 | 38.52% | 6,640 |
| [Qwen4-35B-A3B](qwen4/) | 2× B300 | CP2 EP2 | 64K / 32K | 204.8 / 206.2 | 16.69% | 25,070 |
| [Inkling 2 Mini](inkling2/) | 2× B300 | CP2 EP2 | 64K / 32K | 224.0 / 229.7 | 19.34% | 17,407 |
| [Inkling 2 Small](inkling2/) | 8× B300 | CP8 EP8 | 128K / 32K | 240.6 / 248.4 | 26.92% | 7,331 |
| [Mistral 5 Nano](mistral5/) | 2× B300 | CP2 EP2 | 64K / 64K | 215.5 / 229.7 | 16.43% | 14,311 |
| [Mistral 5 Flash](mistral5/) | 8× B300 | CP8 EP8 | 96K / 64K | 206.9 / 219.0 | 22.29% | 5,212 |
| [Muse Glimmer 1.5](muse_glimmer/) | 1× B300 | — | 16K / 16K | 191.0 / 191.2 | 50.03% | 9,694 |
| [Muse Glimmer 1.5](muse_glimmer/) | 2× B300 | CP2 FSDP2 | 32K / 32K | 170.5 / 177.3 | 46.76% | 8,661 |

### Whole-layer checkpointing

These runs use `--activation-checkpointing layer`, which only saves residuals of
each layer for the backward pass. This reduces long-context memory usage.

| Model | GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 64.5 / 71.4 | 30.39% | 5,238 |
| [DeepSeek V4.1 Flash](deepseek_v41/) | 8× B300 | CP8 EP8 | 512K / 256K | 199.0 / 216.4 | 18.25% | 5,309 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 4× B300 | CP4 EP4 FSDP4 | 128K / 32K | 215.0 / 234.1 | 27.38% | 2,922 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 4× B300 | CP4 EP4 FSDP4 | 128K / 128K | 222.6 / 255.2 | 32.77% | 1,603 |
| [Kimi K3](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 143.5 / 166.5 | 21.72% | 666 |
| [Kimi K3.1 Pro](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 142.9 / 166.7 | 19.95% | 1,107 |
| [GLM-5.3](glm5/) | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 240.8 / 253.0 | 17.05% | 1,827 |
| [GLM-5.3-Flash](glm5/)† | 4× B300 | CP4 EP4 | 256K / 256K | 217.9 / 225.9 | 18.07% | 5,421 |
| [GLM-5.4](glm5/) | 8× B300 | CP8 EP8 | 256K / 256K | 206.5 / 231.1 | 18.63% | 1,499 |
| [Muse Glimmer 1.5](muse_glimmer/) | 2× B300 | CP2 FSDP2 | 256K / 256K | 166.3 / 173.3 | 36.91% | 4,262 |

_† These runs use `--activation-checkpointing layer_offload`, which offloads layer residuals to host DRAM._

The whole-layer examples below use `modal_bench` on Blackwell. Set
`LOOM_HF_VOLUME` to a Modal Volume with the Hugging Face Hub cache at its
root. Supply a [token file](../token_file.py) for each preset. For a shorter
ShareGPT sample, run the following with the same model and CP degree.

```bash
uv run python -m examples.prepare_data --model deepseek-v4.1-flash \
    --context-length 32768 --cp 8 --output deepseek.npz
```

## GPT-OSS ([#1](https://github.com/modal-labs/loom/pull/1))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model gpt-oss-20b --cp 2 --ep 2 \
    --context-length 32768 --microbatch-tokens 131072 --steps 2
```

Use `--model gpt-oss-120b` for the larger model. Both sizes share the Harmony
tokenizer and alternate sliding-window and full attention. For pretrained
LoRA, Loom keeps the checkpoint's MXFP4 expert weights.
Blackwell uses MXFP8 activations (W4A8) and MXFP8 input gradients.
Hopper decodes each projection to BF16. Full fine-tuning loads trainable
BF16 experts.

## Qwen3 ([#3](https://github.com/modal-labs/loom/pull/3))

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3-4b --context-length 32768 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3-8b --cp 2 --fsdp 2 \
    --context-length 32768 --microbatch-tokens 131072 --steps 2
```

FP8 presets require pretrained weights, BF16 activations and LoRA. Loom
stores E4M3 weights with one scale per 128×128 block. FSDP shards must align
to 128 rows. Blackwell decodes each projection to BF16. Hopper uses PyTorch
`scaled_mm` for FP8 forward and BF16 for input gradients.

## Qwen3.5 ([#5](https://github.com/modal-labs/loom/pull/5))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --cp 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-35b-a3b --cp 2 --ep 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536 --steps 2
```

The Qwen3.5, 3.6 and 3.8 presets share a hybrid decoder. Gated DeltaNet
carries state across ranks in document order. It uses FlashQLA for 128-wide
BF16 heads on Blackwell and FLA otherwise. FlashQLA compiles TileLang kernels
with NVCC on first use. Both preactivation policies rebuild the output gate
during backward.

On MoE models, LoRA covers shared and routed experts. The shared expert
stays local and routers stay frozen.

## Qwen4 ([#5](https://github.com/modal-labs/loom/pull/5))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen4-35b-a3b --cp 2 --ep 2 \
    --context-length 32768 --microbatch-tokens 65536 --steps 2
```

Qwen4 uses masked FA4 for the forward pass. On Blackwell it skips unselected
keys in the backward pass for long prefixes. Its frozen n-gram table takes
**38.15 GiB of pinned memory per host**. GPUs read only the selected rows.

### Qwen4 full fine-tuning

Full fine-tuning keeps the n-gram table and the attention indexer frozen. The
indexer selects key groups with a hard top-k, which gives it no gradient.

For local BF16 experts, Loom saves one input row per token and rebuilds
the rows for each selected expert during backward. It also replays the down
projection from its BF16 input to compute router gradients.

These runs use BF16 training with pretrained weights on eight B300s,
FSDP8, EP1, `--lora-rank 0` and `preact_mxfp8`. Each step trains on 524,288
synthetic tokens in two microbatches per GPU. MFU includes AdamW.

| CP | Batch / context | Peak HBM (GiB) | Step ms | MFU | Tokens/s/GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32,768 / 32,768 | 235.4 / 241.7 | 3,531 | 17.44% | 18,558 |
| 2 | 65,536 / 65,536 | 236.8 / 242.9 | 3,706 | 16.66% | 17,683 |
| 4 | 139,264 / 64,512 | 248.1 / 254.7 | 3,774 | 16.35% | 17,363 |
| 8 | 262,144 / 64,512 | 241.3 / 247.8 | 3,873 | 15.93% | 16,919 |

CP1 and CP2 use equal-length documents. CP4 and CP8 pack ten documents
of lengths `[63, 57, 50, 48, 38, 62, 58, 52, 47, 37] × 1,024` tokens in that
order. To reproduce the CP2 run, set `LOOM_HF_VOLUME` to the volume
containing the pretrained cache.

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model qwen4-35b-a3b --weights pretrained --lora-rank 0 \
    --cp 2 --ep 1 --fsdp 8 --seq-len 65536 --microbatches 2 --warmup 2 --steps 5
```

## Inkling 2 ([#4](https://github.com/modal-labs/loom/pull/4))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model inkling-2-mini --cp 2 --ep 2 \
    --context-length 32768 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_train::main \
    --model inkling-2-small --cp 8 --ep 8 \
    --context-length 32768 --microbatch-tokens 131072 --steps 2
```

Mini and Small use BF16 activations. LoRA adapts six attention projections,
the gate, up and down projections of each routed expert, and the output head.
The router and NVFP4/MXFP8 base weights stay frozen. Keep FSDP at or below EP.
Mini shares its middle 12 layers and their adapters across three passes and
rebuilds recurrent gates from saved rank-64 intermediates.

Both models apply learned relative bias to the most recent 1,024 tokens.
Blackwell uses FA4 for this window and Hopper uses Triton. Global layers
use FA4 for older keys and merge the two ranges using their log normalizers.

## DeepSeek V4.1 Flash ([#8](https://github.com/modal-labs/loom/pull/8))

```bash
export LOOM_HF_VOLUME=your-hf-cache
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model deepseek-v4.1-flash --weights pretrained --token-file deepseek.npz \
    --cp 8 --ep 8 --microbatch-tokens 524288 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2
```

Use the same preset for data preparation and training. The original Flash,
[1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and
[1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) share
the text architecture but use different chat templates. All require Blackwell and LoRA.
Adapters cover `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, shared and routed experts,
and the output head. The compressor, indexer, router, mHC and Engram stay frozen.

Loom decodes 32×32 FP8 dense weights to BF16 at load time. The routed
gate, up and down projections use MXFP4 weights and MXFP8 activations
(W4A8) with MXFP8 input gradients. Each host shares **189 GiB of pinned
memory** for the MXFP8 Engram tables.

## Kimi K2.6 NVFP4 ([#18](https://github.com/modal-labs/loom/pull/18))

```bash
LOOM_GPU=B300:4 uv run modal run -m modal_bench::main \
    --model kimi-k2.6-nvfp4 --weights pretrained --token-file kimi-32k.npz \
    --cp 4 --ep 4 --fsdp 4 --microbatch-tokens 131072 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2
```

For 128K context, use a 128K token file.

The [NVIDIA checkpoint](https://huggingface.co/nvidia/Kimi-K2.6-NVFP4)
requires Blackwell and LoRA. The text decoder uses dense MLA with YaRN.
Loom keeps the routed experts in NVFP4, scales activations dynamically and
computes input gradients in MXFP8.

## Kimi K3 and K3.1 Pro ([#11](https://github.com/modal-labs/loom/pull/11))

```bash
LOOM_GPU=GB200:16 uv run modal run -m modal_bench::main \
    --model kimi-k3.1-pro --weights pretrained --token-file kimi.npz \
    --cp 16 --ep 16 --fsdp 16 --microbatch-tokens 262144 \
    --activation-checkpointing layer_offload --lr 1e-4 --warmup 1 --steps 2
```

K3 uses full gated multi-head latent attention (MLA) with FA4. K3.1 Pro
uses sparse MLA. CP gathers compact KV latents and runs MLA on zigzag
queries. FSDP shards dense weights. Routed experts use MXFP4 weights and
MXFP8 activations (W4A8) with MXFP8 input gradients. Data preparation runs
custom tokenizer code from each [pinned revision](kimi_k3/checkpoint.py).

At 256K with CP16, `layer_offload` keeps 8 residual block inputs on the GPU
and offloads the other 85 (18.6 GiB per GPU in BF16).

## GLM-5.3 and GLM-5.3-Flash ([#11](https://github.com/modal-labs/loom/pull/11))

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model glm-5.3 --weights pretrained --token-file glm.npz \
    --cp 8 --ep 8 --fsdp 8 --microbatch-tokens 262144 \
    --activation-checkpointing layer --lr 1e-4 --warmup 1 --steps 2

LOOM_GPU=B300:4 uv run modal run -m modal_bench::main \
    --model glm-5.3-flash --weights pretrained --token-file glm-flash.npz \
    --cp 4 --ep 4 --microbatch-tokens 262144 \
    --activation-checkpointing layer_offload --lr 1e-4 --warmup 1 --steps 2
```

Both models decode 128×128 FP8 blocks to BF16 at load time.
GLM-5.3 shares sparse MLA selections across groups of four layers after
the first two. Flash interleaves sparse MLA with Kimi Delta Attention.

Full fine-tuning on Flash updates the router weights. The sparse attention
indexer and expert selection biases stay frozen because they only choose
discrete indices. Use a Flash token file with documents up to 32K tokens.

```bash
LOOM_GPU=GB200:32 uv run modal run -m modal_bench::main \
    --model glm-5.3-flash --weights pretrained --token-file glm-flash.npz \
    --lora-rank 0 --cp 8 --ep 32 --fsdp 32 --microbatch-tokens 32768 \
    --activation-checkpointing layer --warmup 2 --steps 3

LOOM_GPU=B300:16 uv run modal run -m modal_bench::main \
    --model glm-5.3-flash --weights pretrained --token-file glm-flash.npz \
    --lora-rank 0 --cp 8 --ep 8 --fsdp 8 --microbatch-tokens 32768 \
    --activation-checkpointing layer --offload-optimizer-state 0.7 --warmup 2 --steps 3
```

With EP32 and FSDP32, `--offload-optimizer-state` moves about 109 GiB of
FP32 master weights and AdamW moments per GPU to pinned host memory.

At 70% optimizer offload, budget about 1.2 TiB of pinned RAM per eight-GPU B300 host.

## GLM-5.4 ([#137](https://github.com/modal-labs/loom/pull/137))

On Blackwell, [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) LoRA training
keeps routed experts in MXFP8 and quantizes their transposes on demand during
backward. The decoder runs 28 middle layers twice, sharing weights and adapters.
The second pass attends to selected keys from the first pass and its own
128-token window.

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model glm-5.4 --weights pretrained --token-file glm.npz \
    --cp 8 --ep 8 --microbatch-tokens 262144 \
    --activation-checkpointing layer --lora-rank 32 --lr 1e-4 --warmup 1 --steps 2
```

Use `--model glm-5.4-mxfp8` to keep the dense and shared projections in
the released 1×32 format and score sparse keys in FP8. The absorbed KV
projection and the indexer's key projection stay in BF16. On eight Blackwell
GPUs with peer access, add `--sampler-tp-size 8 --ep 8` to match the sampler's
projection and expert reductions. Loom computes its own sparse keys and
expert routes. Repacking can change gradient rounding even when scores match.

## Mistral 5 ([#88](https://github.com/modal-labs/loom/pull/88))

```bash
export LOOM_HF_VOLUME=your-hf-cache
LOOM_GPU=B300:2 uv run modal run -m modal_bench::main \
    --model mistral-5-nano-preview --weights pretrained --token-file nano.npz \
    --cp 2 --ep 2 --microbatch-tokens 65536 --lr 1e-4 --warmup 1 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model mistral-5-flash-preview --weights pretrained --token-file flash.npz \
    --cp 8 --ep 8 --microbatch-tokens 98304 --lr 1e-4 --warmup 1 --steps 2
```

[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
require Blackwell and LoRA. For 64K context, prepare each token file with
the matching preset and CP degree. Both models use the Tekken tokenizer
and interleave gated delta products with sparse multi-query attention.

LoRA adapts the mixer projections, dense and shared MLPs, latent projections,
routed experts and output head. Each routed expert has an up and a down
projection with clamped squared ReLU between them. The MXFP4 base weights
stay frozen and use MXFP8 inputs and input gradients.

With `train_mlp=True`, Mistral 5 saves adapters in Loom's expert format.
Older Mistral 5 PEFT snapshots with MLP adapters lack the routed factors
required by this configuration.

## Muse Glimmer 1.5 ([#93](https://github.com/modal-labs/loom/pull/93))

The [BF16 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
uses gated GQA and supports LoRA and full text fine-tuning (`--lora-rank 0`).
Keep EP at 1. The frozen image encoder expands one `<|patch|>` placeholder.

Glimmer benchmarks use one synthetic sequence per microbatch. The 16K and
32K runs process 64K tokens per step. The 256K run checkpoints whole layers.

```bash
LOOM_HF_VOLUME=your-hf-cache LOOM_GPU=B300:2 uv run modal run -m modal_bench::main \
    --model muse-glimmer-1.5 --weights pretrained --lora-rank 32 --lr 1e-4 \
    --cp 2 --fsdp 2 --seq-len 262144 --microbatches 1 --warmup 2 --steps 3 \
    --activation-checkpointing layer
```
