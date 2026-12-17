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
| [Qwen4 MoE](qwen4/) | `qwen4-35b-a3b` | 1,048,576 | Text, Image |  |
| [Inkling 2](inkling2/) | `inkling-2-mini`, `inkling-2-small` | 1,048,576 | Text, Image |  |
| [DeepSeek V4.1 Flash](deepseek_v41/) | `deepseek-v4.1-flash{,-1017,-1214}` | 1,048,576 | Text, Image |  |
| [Kimi K2.6 NVFP4](kimi_k2/) | `kimi-k2.6-nvfp4` | 262,144 | Text, Image |  |
| [Kimi K3](kimi_k3/) | `kimi-k3`, `kimi-k3.1-pro` | 1,048,576 | Text, Image |  |
| [GLM-5.3](glm5/) | `glm-5.3` | 1,048,576 | Text |  |
| [GLM-5.3-Flash](glm5/) | `glm-5.3-flash` | 1,048,576 | Text, Image | ✔️ |

On supported models, use `--lora-rank 0` for full fine-tuning with AdamW.
On Blackwell, add `--training-precision mxfp8` to use MXFP8 with stochastic rounding.

**Context parallelism (CP)** splits each document into mirrored chunks. Loom
pads to a multiple of twice the CP degree and gives each rank an early and a
late chunk (zigzag).

**Expert parallelism (EP)** shards routed experts across GPUs with mutual
peer access. The [MoonEP-style planner](../kernels/moe/placement.py) balances
expert assignments so routing skew doesn't increase saved preactivation memory.

### Batch invariance for LoRA

The native `Trainer.forward` and `Trainer.forward_backward` paths use
document boundaries by default, including with a single LoRA slot.
Reordering or resizing other adapters' documents preserves a document's
scores and its adapter's gradients. Keep the target adapter's own documents
in the same order, with the same masks and data-rank assignment for each
update. Tests hold hardware, parallelism and precision fixed. A custom loss
that combines documents can couple their gradients. Standalone SFT uses a
global token mean, so changing the number of labels changes its scale.

Pass a tuple of stable strings or integers as `Microbatch.document_ids`,
one per packed document or input row. For example, use
`document_ids=("req-73/0", "req-73/1")` for two repetitions of one request.
Loom derives independent Philox streams from the document ID, logical layer
(including repeated passes in Inkling) and the seed on the first rank of the
document's CP group. With stochastic rounding, reuse IDs to replay a gradient.
When IDs are omitted, Loom samples fresh ones at microbatch construction
and preserves them through sorting and splitting. Use explicit IDs to replay
across separately constructed microbatches and restarts.

Each MoE layer dispatches the pack once and can replay its CUDA graphs
as the document mix changes. With EP, the expert owner reads routed rows
from its peers and computes each document's LoRA weight gradients in a
fixed order. This costs peer bandwidth and temporary storage. FSDP still
shards the base weights. Loom keeps trainable LoRA parameters local to
each replica or expert owner until the optimizer step, including for a
single slot. This increases memory use for single-slot FSDP. For NVFP4
experts with stochastic weight conversion, the backward pass also converts
a weight transpose for each active expert and document. Short documents
can make that conversion a significant fraction of the step.

On Blackwell, the routed GDN and KDA paths move context cuts to 64-token
boundaries within each document and pass FP32 state in rank order. Sliding
attention keeps key tiles aligned to the document. [Prefix tests](prefix_test.py)
compare scores before and after appending text. Exact agreement with an
external sampler also requires matching its kernels, weights, and log-probability
calculation.

## LoRA performance

These [fixed-batch benchmarks](../../README.md#benchmark-a-fixed-batch) used
rank-32 LoRA and about a million input tokens per step. Timing includes
forward, backward and AdamW after warmup. MFU counts unpadded model FLOPs
against dense BF16 peak.

Document lengths are roughly uniform in `[512, context]`. Kimi and GLM use
Project Gutenberg excerpts. The other models use ShareGPT.
The microbatch size bounds the context length, subject to the checkpoint limit.

### Saved preactivations

These runs use `--activation-checkpointing preact_mxfp8` (default), which saves
attention data and MoE/MLP intermediates to avoid recompute.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [GPT-OSS-20B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 105.9 | 39.36% | 41,563 |
| [GPT-OSS-120B](gpt_oss/) | 2× B300 | CP2 EP2 | 128K / 32K | 185.9 | 37.09% | 27,059 |
| [Qwen3-4B](qwen3/) | 1× B300 | — | 64K / 32K | 167.7 | 44.56% | 27,952 |
| [Qwen3-4B FP8](qwen3/) | 1× B300 | — | 64K / 32K | 164.3 | 45.22% | 28,370 |
| [Qwen3-8B](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 219.5 | 44.14% | 19,801 |
| [Qwen3-8B FP8](qwen3/) | 2× B300 | CP2 FSDP2 | 128K / 32K | 215.9 | 45.26% | 20,302 |
| [Qwen3.5-4B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 107.8 | 35.93% | 30,950 |
| [Qwen3.5-35B-A3B](qwen3_5/) | 2× B300 | CP2 EP2 FSDP2 | 64K / 64K | 164.6 | 25.96% | 24,917 |
| [Qwen3.8-27B](qwen3_5/) | 4× B300 | CP4 FSDP4 | 64K / 64K | 181.0 | 39.21% | 6,758 |
| [Qwen4-35B-A3B](qwen4/) | 2× B300 | CP2 EP2 | 64K / 32K | 211.4 | 16.91% | 25,404 |
| [Inkling 2 Mini](inkling2/) | 4× B300 | CP4 EP4 | 96K / 32K | 159.3 | 19.32% | 17,726 |
| [Inkling 2 Small](inkling2/) | 8× B300 | CP8 EP8 | 96K / 32K | 196.5 | 27.94% | 7,694 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 32K / 32K | 220.8 | 21.25% | 2,268 |

### Whole-layer checkpointing

These runs use `--activation-checkpointing layer`, which only saves residuals of
each layer for the backward pass. This reduces long-context memory usage.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](qwen3_5/) | 2× B300 | CP2 FSDP2 | 64K / 64K | 65.9 | 31.59% | 5,445 |
| [DeepSeek V4.1 Flash](deepseek_v41/) | 8× B300 | CP8 EP8 | 512K / 256K | 194.8 | 17.89% | 5,224 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 32K / 32K | 93.3 | 17.81% | 1,901 |
| [Kimi K2.6 NVFP4](kimi_k2/) | 8× B300 | CP8 EP8 FSDP8 | 128K / 128K | 115.7 | 29.19% | 1,428 |
| [Kimi K3](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 167.0 | 20.06% | 615 |
| [Kimi K3.1 Pro](kimi_k3/)† | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 146.1 | 21.28% | 1,180 |
| [GLM-5.3](glm5/) | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 240.8 | 17.28% | 1,852 |
| [GLM-5.3-Flash](glm5/) | 8× B300 | CP8 EP8 | 256K / 256K | 160.7 | 17.47% | 5,241 |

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

Qwen4 uses sparse indexed attention for long prefixes on Blackwell and masked
FA4 for short prefixes and Hopper. Its frozen n-gram table takes **38.15 GiB
of pinned memory per host**. GPUs read only the selected rows.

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
