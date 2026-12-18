# Supported models

Pass a preset to `--model` or [`build_model`](factory.py). The SFT example
defaults to `gpt-oss-20b`. Context is the checkpoint limit in tokens.
See [LoRA performance](#lora-performance) for measured GPU configurations.
LoRA adapts attention, the MLP and the output head by default.

To use a local snapshot, call `build_model("qwen3.5-4b", weights="pretrained", directory="/models/qwen3.5-4b")`.
Supply the files for the matching preset. Loom reads them locally and records
the directory as the adapter's base model. Omit `directory` to use the pinned
Hugging Face revision.

| Architecture | Presets | Context | Multimodal | Full fine-tuning |
| --- | --- | ---: | --- | :--- |
| [GPT-OSS](gpt_oss/) | `gpt-oss-20b`, `gpt-oss-120b` | 131,072 | Text | ✔️ |
| [Qwen3](qwen3/) | `qwen3-{4b,8b}`, `qwen3-{4b,8b}-fp8` | 40,960 | Text | ✔️ (non-FP8) |
| [Qwen3.5 dense](qwen3_5/) | `qwen3.5-{0.8b,2b,4b,9b,9b-base,27b}`<br>`qwen3.6-27b`, `qwen3.8-27b` | 262,144 | Text, Image | ✔️ |
| [Qwen3.5 MoE](qwen3_5/) | `qwen3.5-{35b-a3b,122b-a10b,397b-a17b}`<br>`qwen3.6-35b-a3b` | 262,144 | Text, Image | ✔️ |
| [Qwen4 MoE](qwen4/) | `qwen4-35b-a3b` | 1,048,576 | Text, Image | ✔️ |
| [Inkling 2](inkling2/) | `inkling-2-mini`, `inkling-2-small` | 1,048,576 | Text, Image |  |
| [DeepSeek V4.1 Flash](deepseek_v41/) | `deepseek-v4.1-flash{,-1017,-1214}` | 1,048,576 | Text, Image |  |
| [Kimi K2.6 NVFP4](kimi_k2/) | `kimi-k2.6-nvfp4` | 262,144 | Text, Image |  |
| [Kimi K3](kimi_k3/) | `kimi-k3`, `kimi-k3.1-pro` | 1,048,576 | Text, Image |  |
| [GLM-5.3](glm5/) | `glm-5.3` | 1,048,576 | Text |  |
| [GLM-5.3-Flash](glm5/) | `glm-5.3-flash` | 1,048,576 | Text, Image | ✔️ |
| [Mistral 5](#mistral-5) | `mistral-5-nano`, `mistral-5-flash` | 1,048,576 | Text, Image |  |

On supported models, use `--lora-rank 0` for full fine-tuning with AdamW.
On Blackwell, add `--training-precision mxfp8` to use MXFP8 with stochastic rounding.

**Context parallelism (CP)** splits each document into mirrored chunks. Loom
pads to a multiple of twice the CP degree and gives each rank an early and a
late chunk (zigzag).

**Expert parallelism (EP)** shards routed experts across GPUs with mutual
peer access. The [MoonEP-style planner](../kernels/moe/placement.py) balances
expert assignments so routing skew doesn't increase saved preactivation memory.

## LoRA performance

These [fixed-batch benchmarks](../../README.md#benchmark-a-fixed-batch) used
rank-32 LoRA and about a million input tokens per step. Timing includes
forward, backward and AdamW after warmup. MFU counts unpadded model FLOPs
against dense BF16 peak.

Document lengths are roughly uniform in `[512, context]`. Kimi, GLM and Mistral 5 use
Project Gutenberg excerpts. The other models use ShareGPT.
The microbatch size bounds the context length, subject to the checkpoint limit.
See [Mistral 5 LoRA performance](#mistral-5-lora-performance) for its
single-GPU and distributed configurations.

### Saved preactivations

These runs use `--activation-checkpointing preact_mxfp8` (default), which saves
attention data and MoE/MLP intermediates to avoid recompute.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [GPT-OSS-20B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 105.6 | 40.41% | 42,671 |
| [GPT-OSS-120B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 185.6 | 37.33% | 27,233 |
| [Qwen3-4B](qwen3/) | 1× B300 | — | 64K / 32K | 167.7 | 45.03% | 28,248 |
| [Qwen3-4B FP8](qwen3/) | 1× B300 | — | 64K / 32K | 164.3 | 44.55% | 27,946 |
| [Qwen3-8B](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 219.9 | 44.94% | 20,160 |
| [Qwen3-8B FP8](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 216.3 | 44.68% | 20,042 |
| [Qwen3.5-4B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 105.2 | 35.12% | 30,253 |
| [Qwen3.5-35B-A3B](qwen3_5/) | 2× B300 | CP2 EP2 FSDP2 | 64K / 64K | 169.7 | 25.21% | 24,201 |
| [Qwen3.8-27B](qwen3_5/) | 4× B300 | CP4 FSDP4 | 64K / 64K | 176.7 | 38.52% | 6,640 |
| [Qwen4-35B-A3B](qwen4/) | 2× B300 | CP2 EP2 | 64K / 32K | 204.8 | 16.69% | 25,070 |
| [Inkling 2 Mini](inkling2/) | 4× B300 | CP4 EP4 | 96K / 32K | 158.3 | 19.02% | 17,444 |
| [Inkling 2 Small](inkling2/) | 8× B300 | CP8 EP8 | 96K / 32K | 183.3 | 27.15% | 7,477 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 32K / 32K | 212.9 | 22.41% | 2,392 |

### Whole-layer checkpointing

These runs use `--activation-checkpointing layer`, which only saves residuals of
each layer for the backward pass. This reduces long-context memory usage.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 64.5 | 30.39% | 5,238 |
| [DeepSeek V4.1 Flash](deepseek_v41/) | 8× B300 | CP8 EP8 | 512K / 256K | 194.8 | 18.87% | 5,510 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 32K / 32K | 93.1 | 16.55% | 1,766 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 128K / 128K | 116.1 | 28.46% | 1,392 |
| [Kimi K3](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 143.5 | 21.29% | 653 |
| [Kimi K3.1 Pro](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 142.7 | 19.82% | 1,099 |
| [GLM-5.3](glm5/) | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 240.8 | 17.05% | 1,827 |
| [GLM-5.3-Flash](glm5/) | 8× B300 | CP8 EP8 | 256K / 256K | 160.7 | 16.83% | 5,048 |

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
    --model gpt-oss-20b --cp 2 --ep 2 --expert-compute mxfp4 \
    --context-length 32768 --microbatch-tokens 131072 --steps 2
```

Use `--model gpt-oss-120b` for the larger model. Both sizes share the Harmony
tokenizer and alternate sliding-window and full attention. On Blackwell,
the runs above used MXFP4 experts and MXFP8 input gradients.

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
synthetic tokens in two microbatches per GPU. MFU includes AdamW and uses
the mean duration of five steps after two warmups. Peak memory is the
maximum allocated by PyTorch on any rank.

| CP | Microbatch cap / longest document | Peak GiB/GPU | Step ms | MFU | Tokens/s/GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32,768 / 32,768 | 235.4 | 3,531 | 17.44% | 18,558 |
| 2 | 65,536 / 65,536 | 236.8 | 3,706 | 16.66% | 17,683 |
| 4 | 139,264 / 64,512 | 248.1 | 3,774 | 16.35% | 17,363 |
| 8 | 262,144 / 64,512 | 241.3 | 3,873 | 15.93% | 16,919 |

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
LOOM_GPU=B300:4 uv run modal run -m modal_train::main \
    --model inkling-2-mini --cp 4 --ep 4 \
    --context-length 32768 --microbatch-tokens 98304 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_train::main \
    --model inkling-2-small --cp 8 --ep 8 \
    --context-length 32768 --microbatch-tokens 98304 --steps 2
```

Mini and Small use BF16 activations and frozen NVFP4/MXFP8 experts. LoRA
adapts six attention projections and the output head. Keep FSDP at or below EP.
Mini shares its middle 12 layers across three passes and rebuilds recurrent
gates from saved rank-64 intermediates.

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
Adapters cover `wq_a`, `wq_b`, `wkv`, `wo_b`, shared and routed experts, and
the output head. The grouped `wo_a` projection, compressor, indexer, router,
mHC and Engram stay frozen.

Loom decodes 32×32 FP8 dense weights to BF16 at load time. Routed experts
use MXFP4 forward and MXFP8 input gradients. Each host shares **189 GiB
of pinned memory** for the MXFP8 Engram tables.

## Kimi K2.6 NVFP4 ([#18](https://github.com/modal-labs/loom/pull/18))

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model kimi-k2.6-nvfp4 --weights pretrained --token-file kimi-32k.npz \
    --cp 8 --ep 8 --fsdp 8 --microbatch-tokens 32768 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2
```

At 32K, use `--activation-checkpointing preact_mxfp8` to avoid layer replay.
For 128K, keep `layer`, supply a 128K token file and set `--microbatch-tokens 131072`.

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
queries. FSDP shards dense weights. Routed experts use MXFP4 forward and
MXFP8 input gradients. Data preparation runs custom tokenizer code from
each [pinned revision](kimi_k3/checkpoint.py).

At 256K with CP16, `layer_offload` keeps 8 residual block inputs on the GPU
and offloads the other 85 (18.6 GiB per GPU in BF16). Budget **32 GiB of
pinned host memory per GPU** for this batch. PyTorch reserved 31.9 GiB
across its different microbatch sizes in a checkpoint storage test.
With `layer`, K3 ran out of memory and K3.1 Pro used 18.2 GiB more GPU memory.

## GLM-5.3 and GLM-5.3-Flash ([#11](https://github.com/modal-labs/loom/pull/11))

```bash
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model glm-5.3 --weights pretrained --token-file glm.npz \
    --cp 8 --ep 8 --fsdp 8 --microbatch-tokens 262144 \
    --activation-checkpointing layer --lr 1e-4 --warmup 1 --steps 2
```

For Flash LoRA, use `--model glm-5.3-flash` with its own token file and omit
`--fsdp 8`. Both models decode 128×128 FP8 blocks to BF16 at load time.
GLM-5.3 shares sparse MLA selections across groups of four layers after
the first two. Flash interleaves sparse MLA with Kimi Delta Attention.

Full fine-tuning on Flash updates the router weights. The sparse attention
indexer and expert selection biases stay frozen because they only choose
discrete indices. To benchmark BF16 full fine-tuning on 32 GB200s,
use a Flash token file with documents up to 32K tokens.

```bash
LOOM_GPU=GB200:32 uv run modal run -m modal_bench::main \
    --model glm-5.3-flash --weights pretrained --token-file glm-flash.npz \
    --lora-rank 0 --cp 8 --ep 32 --fsdp 32 --microbatch-tokens 32768 \
    --activation-checkpointing layer --warmup 2 --steps 3
```

With EP32 and FSDP32, `--offload-optimizer-state` moves about 73 GiB of
FP32 AdamW moments per GPU to pinned host memory between updates.

## Mistral 5

[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
use Mistral's consolidated safetensors and Tekken tokenizer. Use the same
preset for data preparation and training.

### LoRA at 64K context

For documents up to 65,536 tokens, start with two B300s for Nano or eight
for Flash. With a cached snapshot and a [fixed token file](../../README.md#benchmark-a-fixed-batch)
for each model, run

```bash
export LOOM_HF_VOLUME=your-hf-cache
LOOM_GPU=B300:2 uv run modal run -m modal_bench::main \
    --model mistral-5-nano --weights pretrained --token-file nano.npz \
    --cp 2 --ep 2 --microbatch-tokens 65536 --lr 1e-4 --warmup 1 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model mistral-5-flash --weights pretrained --token-file flash.npz \
    --cp 8 --ep 8 --microbatch-tokens 98304 --lr 1e-4 --warmup 1 --steps 2
```

Both runs use the default `--activation-checkpointing preact_mxfp8`.
On Nano, add `--fsdp 2 --activation-checkpointing layer` to reduce peak memory
from 222.5 to 65.2 GiB per GPU.

For documents up to 32K, replace the Nano parallelism and microbatch flags
with `--ep 2 --microbatch-tokens 32768` to process independent documents on
each GPU. To fit 32K on a single B300, use `LOOM_GPU=B300` and
`--microbatch-tokens 32768 --head-chunk-size 1024 --moe-cuda-graph-max-tokens 0`
without CP or EP. For Flash at 32K, use the same eight B300s with
`--cp 4 --ep 8 --microbatch-tokens 49152 --head-chunk-size 2048`.

### Architecture and precision

The [decoder](mistral5/) interleaves gated delta products with sparse
multi-query attention. CP keeps each recurrent scan contiguous and restores
the zigzag layout for attention. In [the forward pass](../kernels/attention/gdp.py),
ranks prepare chunks and compute outputs in parallel. Only the recurrent
state passes between ranks in document order, in FP32. In
[backward](../kernels/attention/gdp_backward.py), each intermediate rank
summarizes how its input state gradient depends on its output state gradient.
Ranks combine these summaries in reverse order. CP2 needs only the last
rank's input state gradient.

LoRA adapts the mixer projections, dense and shared MLPs, latent expert
input and output projections, and output head.
The router, indexer, individual routed experts and vision tower remain frozen.
The inference drafter is omitted.

Training requires Blackwell. The routed experts use MXFP4 weights, MXFP8
inputs and MXFP8 input gradients. Attention and indexing use BF16, so the
selected keys can differ from inference with an FP8 cache. For images, pass
one placeholder (token 10) to [`VisionEncoder`](vision.py), which inserts
the image features and row delimiters.

### Mistral 5 LoRA performance

These B300 measurements use the [fixed-batch method](#lora-performance)
with one warmup step and two timed steps. Each step processes excerpts from
Project Gutenberg books 2600 and 1184. The 64K batch has 1,045,499 tokens
in 30 documents, the longest with 63,965 tokens. The 32K batch has 1,047,068
tokens. Peak memory is the largest PyTorch allocation peak across ranks.
Microbatch size is the token limit per data-parallel replica before CP splits
the documents. The 64K preactivation runs use the parallel gated delta
product implementation. The two-GPU Nano preactivation run at 64K also
splits sparse attention backward at an independent KV boundary. The 32K and
layer-checkpointed measurements predate both changes.

| Model | GPUs | Parallelism | Checkpointing | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU | Est. revenue $/GPU-hr |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 2× B300 | CP2 EP2 | MXFP8 preactivations | 64K / 64K | 222.5 | 15.34% | 13,623 | $36.78 |
| Nano | 2× B300 | CP2 EP2 FSDP2 | Layer | 64K / 64K | 65.2 | 10.21% | 9,065 | $24.47 |
| Nano | 4× B300 | CP4 EP4 | MXFP8 preactivations | 112K / 64K | 183.1 | 14.13% | 12,550 | $33.89 |
| Flash | 8× B300 | CP8 EP8 | MXFP8 preactivations | 96K / 64K | 177.4 | 22.02% | 5,210 | $28.14 |
| Nano | 1× B300 | — | MXFP8 preactivations | 32K / 32K | 240.9 | 16.50% | 14,722 | $39.75 |
| Nano | 2× B300 | DP2 EP2 | MXFP8 preactivations | 32K / 32K | 219.2 | 16.81% | 14,995 | $40.49 |
| Nano | 2× B300 | CP2 EP2 | MXFP8 preactivations | 64K / 32K | 217.2 | 14.64% | 13,061 | $35.27 |
| Nano | 4× B300 | CP4 EP4 | MXFP8 preactivations | 144K / 32K | 233.3 | 11.58% | 10,330 | $27.89 |
| Flash | 8× B300 | CP8 EP8 | MXFP8 preactivations | 64K / 32K | 139.1 | 12.01% | 2,851 | $15.40 |
| Flash | 8× B300 | DP2 CP4 EP8 | MXFP8 preactivations | 48K / 32K | 164.3 | 16.93% | 4,021 | $21.71 |

Revenue assumes sustained throughput and billing for all unpadded tokens.
For a market comparison, the estimates use [Tinker's 64K training prices](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
for two other hybrid MoEs, Inkling 2 Mini ($0.75 per million tokens) for Nano
and Inkling 2 Small ($1.50) for Flash. Actual Mistral 5 training prices may differ.
