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
| [GLM-5.4](glm5/) | `glm-5.4` | 1,048,576 | Text, Image |  |
| [Mistral 5](mistral5/) | `mistral-5-{nano,flash}-preview` | 1,048,576 | Text, Image |  |
| [Muse Glimmer 1.5](muse_glimmer/) | `muse-glimmer-1.5` | 1,048,576 | Text, Image | ✔️ |
| [Amazon Ergo](ergo/) (experimental, Blackwell) | `ergo` | 1,048,576 | Text |  |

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

“Batch” is the microbatch token limit per CP group. Divide by the CP degree
for the per-GPU limit. “Context” is the longest document in the batch.

### Saved preactivations

These runs use `--activation-checkpointing preact_mxfp8` (default), which saves
attention data and MoE/MLP intermediates to avoid recompute.

| Model | GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [GPT-OSS-20B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 114.4 / 131.6 | 39.62% | 41,837 |
| [GPT-OSS-120B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 199.0 / 219.6 | 38.18% | 27,852 |
| [Qwen3-4B](qwen3/) | 1× B300 | — | 64K / 32K | 167.7 / 168.9 | 45.03% | 28,248 |
| [Qwen3-4B FP8](qwen3/) | 1× B300 | — | 64K / 32K | 164.3 / 165.5 | 44.55% | 27,946 |
| [Qwen3-8B](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 219.9 / 224.6 | 44.94% | 20,160 |
| [Qwen3-8B FP8](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 216.3 / 220.9 | 44.68% | 20,042 |
| [Qwen3.5-4B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 105.2 / 109.5 | 35.12% | 30,253 |
| [Qwen3.5-35B-A3B](qwen3_5/) | 2× B300 | CP2 EP2 FSDP2 | 64K / 64K | 162.1 / 167.5 | 25.05% | 24,049 |
| [Qwen3.8-27B](qwen3_5/) | 4× B300 | CP4 FSDP4 | 64K / 64K | 176.7 / 183.1 | 38.52% | 6,640 |
| [Qwen4-35B-A3B](qwen4/) | 2× B300 | CP2 EP2 | 64K / 32K | 186.4 / 189.5 | 18.08% | 27,168 |
| [Inkling 2 Mini](inkling2/) | 2× B300 | CP2 EP2 | 64K / 32K | 223.8 / 228.5 | 20.32% | 18,295 |
| [Inkling 2 Small](inkling2/) | 8× B300 | CP8 EP8 | 128K / 32K | 240.6 / 247.9 | 27.85% | 7,584 |
| [Mistral 5 Nano](mistral5/) | 2× B300 | CP2 EP2 | 64K / 64K | 215.4 / 227.4 | 18.93% | 16,491 |
| [Mistral 5 Flash](mistral5/) | 8× B300 | CP8 EP8 | 96K / 64K | 206.8 / 218.9 | 24.88% | 5,817 |
| [Muse Glimmer 1.5](muse_glimmer/) | 1× B300 | — | 16K / 16K | 191.0 / 191.2 | 50.03% | 9,694 |
| [Muse Glimmer 1.5](muse_glimmer/) | 2× B300 | CP2 FSDP2 | 32K / 32K | 170.5 / 177.3 | 46.76% | 8,661 |

### Whole-layer checkpointing

These runs use `--activation-checkpointing layer`, which only saves residuals of
each layer for the backward pass. This reduces long-context memory usage.

| Model | GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 64.5 / 71.4 | 30.39% | 5,238 |
| [DeepSeek V4.1 Flash](deepseek_v41/)† | 8× B300 | CP8 EP8 | 512K / 256K | 111.1 / 134.6 | 21.24% | 6,177 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 4× B300 | CP4 EP4 FSDP4 | 128K / 32K | 216.6 / 243.4 | 28.18% | 3,008 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 4× B300 | CP4 EP4 FSDP4 | 128K / 128K | 219.1 / 248.7 | 32.71% | 1,600 |
| [Kimi K3](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 143.5 / 166.2 | 21.83% | 670 |
| [Kimi K3.1 Pro](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 146.1 / 169.6 | 21.22% | 1,177 |
| [GLM-5.3](glm5/) | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 158.8 / 175.2 | 20.78% | 2,226 |
| [GLM-5.3-Flash](glm5/)† | 4× B300 | CP4 EP4 | 256K / 256K | 146.7 / 165.2 | 18.99% | 5,697 |
| [GLM-5.4](glm5/) | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 174.3 / 197.9 | 23.94% | 1,927 |
| [Muse Glimmer 1.5](muse_glimmer/) | 2× B300 | CP2 FSDP2 | 256K / 256K | 166.3 / 173.3 | 36.91% | 4,262 |
| [Amazon Ergo](ergo/)† | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 129.2 / 172.8 | 28.70% | 1,779 |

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
    --context-length 32768 --microbatch-tokens 131072
```

Use `--model gpt-oss-120b` for the larger model. Loom keeps the MXFP4 base
weights when training LoRA, with MXFP8 activations (W4A8) and MXFP8 input
gradients on Blackwell. Hopper decodes each projection to BF16.

### GPT-OSS full fine-tuning

These runs use pretrained weights, `--lora-rank 0`, `--training-precision mxfp8`
and `--activation-checkpointing layer_offload`. Each step trains on the same
1,047,068 ShareGPT tokens.

| Model | GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| GPT-OSS-20B | 2× B300 | CP2 EP2 | 128K / 32K | 172.2 / 179.3 | 36.38% | 29,048 |
| GPT-OSS-120B | 8× B300 | CP2 EP8 | 128K / 32K | 234.2 / 248.2 | 31.55% | 17,487 |

## Qwen3 ([#3](https://github.com/modal-labs/loom/pull/3))

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3-4b --context-length 32768 --microbatch-tokens 65536

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3-8b --cp 2 --fsdp 2 \
    --context-length 32768 --microbatch-tokens 131072
```

FP8 presets require pretrained weights, BF16 activations and LoRA. Loom
stores E4M3 weights with one scale per 128×128 block. FSDP shards must align
to 128 rows. Blackwell decodes each projection to BF16. Hopper uses PyTorch
`scaled_mm` for FP8 forward and BF16 for input gradients.

## Qwen3.5 ([#5](https://github.com/modal-labs/loom/pull/5))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --cp 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-35b-a3b --cp 2 --ep 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536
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
    --context-length 32768 --microbatch-tokens 65536
```

Qwen4 uses FlashTopK to select groups of four keys. On Blackwell, its custom
CuTe DSL kernel for QSA gives bitwise-identical results for prefill and
single queries with the same mask. Its backward cache uses up to 4.01 GiB
per 32K local queries. Other GPUs use FlashAttention-4.

The frozen n-gram table uses **38.15 GiB of pinned memory per host**.

### Qwen4 full fine-tuning

Full fine-tuning keeps the n-gram table and the attention indexer frozen.

These runs use BF16 training with pretrained weights, EP1, `--lora-rank 0`
and `preact_mxfp8`. Each step trains on 524,288 synthetic tokens.

| GPUs | Parallelism | Batch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| 8× B300 | CP1 FSDP8 | 32K / 32K | 238.4 / 247.0 | 18.69% | 19,893 |
| 8× B300 | CP2 FSDP8 | 64K / 64K | 239.9 / 248.2 | 18.07% | 19,173 |
| 8× B300 | CP4 FSDP8 | 136K / 63K | 251.2 / 259.5 | 17.80% | 18,911 |
| 8× B300 | CP8 FSDP8 | 256K / 63K | 244.4 / 252.8 | 17.28% | 18,360 |
| 8× B300 | CP8 FSDP8 | 256K / 256K | 248.6 / 258.2 | 15.20% | 15,930 |

The two 63K context runs pack ten documents of lengths
`[63, 57, 50, 48, 38, 62, 58, 52, 47, 37] × 1,024` tokens in that order.
The other runs use one full-length document per microbatch per data parallel rank.

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model qwen4-35b-a3b --weights pretrained --lora-rank 0 \
    --cp 2 --ep 1 --fsdp 8 --seq-len 65536 --microbatches 2 --warmup 2 --steps 5
```

## Inkling 2 ([#4](https://github.com/modal-labs/loom/pull/4))

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model inkling-2-mini --cp 2 --ep 2 \
    --context-length 32768 --microbatch-tokens 65536

LOOM_GPU=B300:8 uv run modal run -m modal_train::main \
    --model inkling-2-small --cp 8 --ep 8 \
    --context-length 32768 --microbatch-tokens 131072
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
    --cp 8 --ep 8 --microbatch-tokens 524288 --activation-checkpointing layer_offload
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
memory** for the MXFP8 Engram tables. At 512K tokens with CP8, `layer_offload`
uses another **1.25 TiB of pinned memory** on the eight-GPU host for layer
inputs (40 layers × 8 ranks × 4 GiB).

## Kimi K2.6 NVFP4 ([#18](https://github.com/modal-labs/loom/pull/18))

```bash
LOOM_GPU=B300:4 uv run modal run -m modal_bench::main \
    --model kimi-k2.6-nvfp4 --weights pretrained --token-file kimi-32k.npz \
    --cp 4 --ep 4 --fsdp 4 --microbatch-tokens 131072 --activation-checkpointing layer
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
    --activation-checkpointing layer_offload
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
    --activation-checkpointing layer

LOOM_GPU=B300:4 uv run modal run -m modal_bench::main \
    --model glm-5.3-flash --weights pretrained --token-file glm-flash.npz \
    --cp 4 --ep 4 --microbatch-tokens 262144 \
    --activation-checkpointing layer_offload
```

For LoRA, both models keep routed experts in 128×128 FP8 blocks and decode
one projection at a time to BF16 for forward and backward.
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
uses MXFP8 for forward and input-gradient GEMMs in routed experts, shared
experts, dense MLPs and ordinary attention projections.

The decoder runs 28 middle layers twice, sharing weights and adapters.
The second pass attends to selected keys from the first pass and its own
128-token window.

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model glm-5.4 --weights pretrained --token-file glm.npz \
    --cp 8 --ep 8 --fsdp 8 --microbatch-tokens 262144 \
    --activation-checkpointing layer
```

## Mistral 5 ([#88](https://github.com/modal-labs/loom/pull/88))

```bash
export LOOM_HF_VOLUME=your-hf-cache
LOOM_GPU=B300:2 uv run modal run -m modal_bench::main \
    --model mistral-5-nano-preview --weights pretrained --token-file nano.npz \
    --cp 2 --ep 2 --microbatch-tokens 65536

LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model mistral-5-flash-preview --weights pretrained --token-file flash.npz \
    --cp 8 --ep 8 --microbatch-tokens 98304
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
    --model muse-glimmer-1.5 --weights pretrained \
    --cp 2 --fsdp 2 --seq-len 262144 --microbatches 1 --warmup 2 --steps 3 \
    --activation-checkpointing layer
```

## Amazon Ergo (experimental)

The [Ergo preset](ergo/) loads [Amazon's MXFP4 checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26)
for LoRA on Blackwell. Both tables use 8× B300 with CP8 EP8 FSDP8, all 64
layers, rank-32 LoRA and AdamW. Peak HBM shows allocated / reserved memory
per GPU. P is the training price in dollars per million tokens.

### 256K context with pretrained weights

Each step packs eight Project Gutenberg book excerpts totaling 1,036,740 tokens
into five microbatches. The longest excerpt has 262,144 tokens. LoRA targets
attention, dense and shared MLPs, routed experts and the output head. AdamW
state stays on GPU. Results average two steps after one warmup.

| Checkpointing | Microbatch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU | Revenue ($/GPU-hr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `layer_offload` | 256K / 256K | 129.2 / 172.8 | 28.70% | 1,779 | 6.40 × P |

```bash
LOOM_HF_VOLUME=your-hf-cache LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model ergo --weights pretrained --cp 8 --ep 8 --fsdp 8 --lora-rank 32 \
    --token-file ergo-256k-data.npz --microbatch-tokens 262144 --head-chunk-size 4096 \
    --activation-checkpointing layer_offload --offload-optimizer-state 0 --warmup 1 --steps 2
```

`layer_offload` uses 64 GiB of pinned host memory per GPU (512 GiB per node)
for the FP32 layer inputs. Use `--activation-checkpointing layer` to keep
these inputs on GPU.

### Earlier benchmarks with synthetic weights and tokens

These runs used two microbatches per step and averaged three steps after two
warmups. Routing can differ with pretrained weights.

| Checkpointing | Microbatch / context | Peak HBM (GiB) | MFU | Tokens/s/GPU | Revenue ($/GPU-hr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `preact_mxfp8` | 32K / 32K | 212.2 / 223.4 | 23.35% | 2,103 | 7.57 × P |
| `layer` | 256K / 32K | 218.3 / 254.6 | 9.46% | 852 | 3.07 × P |
| `layer_offload` | 256K / 32K | 157.2 / 210.9 | 20.83% | 1,876 | 6.76 × P |

Each 256K microbatch contained eight 32K documents. The 32K tokens per GPU
exceeded the 16K limit for MoE CUDA graphs. The `layer` run logged allocation
retries on all eight GPUs. With `layer_offload`, Loom moved FP32 residuals to
pinned host memory (up to 64 GiB per GPU) and logged no allocation retries.
The 256K runs matched on loss and gradient norm at every timed step. They ran
on different CPU hosts (Intel for `layer`, AMD for `layer_offload`).
