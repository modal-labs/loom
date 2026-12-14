# Supported models

Pass a preset to `--model` or [`build_model`](factory.py). The SFT example
defaults to `gpt-oss-20b`. Context is the checkpoint limit in tokens.
See [LoRA performance](#lora-performance) for measured GPU configurations.

| Architecture | Presets | Context |
| --- | --- | ---: |
| [GPT-OSS](gpt_oss/) | `gpt-oss-20b`, `gpt-oss-120b` | 131,072 |
| [Qwen3](qwen3/) | `qwen3-4b`, `qwen3-8b`, `qwen3-4b-fp8`, `qwen3-8b-fp8` | 40,960 |
| [Qwen3.5 dense](qwen3_5/) | `qwen3.5-{0.8b,2b,4b,9b,9b-base,27b}`, `qwen3.6-27b`, `qwen3.8-27b` | 262,144 |
| [Qwen3.5 MoE](qwen3_5/) | `qwen3.5-{35b-a3b,122b-a10b,397b-a17b}`, `qwen3.6-35b-a3b` | 262,144 |
| [Qwen4 MoE](qwen4/) | `qwen4-35b-a3b` | 1,048,576 |
| [Inkling 2](inkling2/) | `inkling-2-mini`, `inkling-2-small` | 1,048,576 |
| [DeepSeek V4.1 Flash](deepseek_v41/) | `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017` | 1,048,576 |
| [Kimi K3](kimi_k3/) | `kimi-k3`, `kimi-k3.1-pro` | 1,048,576 |
| [GLM-5.3](glm5/) | `glm-5.3`, `glm-5.3-flash` | 1,048,576 |

**Context parallelism (CP)** splits each document into mirrored chunks. Loom
pads to a multiple of twice the CP degree and gives each rank an early and a
late chunk (zigzag).

**Expert parallelism (EP)** shards routed experts. Leave EP at 1 for dense
models. Both EP transports [balance routes](../kernels/moe/placement.py)
across ranks while keeping expert ownership fixed. On GPT-OSS-20B with
CP2 EP2, each GPU owns 16 experts. A full 128K microbatch gives each GPU
64K tokens and 256K expert assignments, even if all tokens pick the same
four experts. This keeps the space for saved expert preactivations predictable.

## LoRA performance

These [fixed-batch benchmarks](../../README.md#benchmark-a-fixed-batch) used
rank-32 LoRA and about a million input tokens per step. Timing includes
forward, backward and AdamW after warmup. MFU counts unpadded model FLOPs
against dense BF16 peak. Peak GiB is the maximum live PyTorch memory
on any GPU.
It excludes external communication buffers and host memory.

Microbatch and context are token caps per CP group and per document,
respectively. K = 1,024. Omitted parallelism degrees are 1. The GPT-OSS-20B
runs use balanced EP. The linked results for other models predate that change.

### Saved preactivations

These runs used `preact_mxfp8` except GPT-OSS-120B, which saved BF16
preactivations. Both Qwen3-8B runs left the output head frozen.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| GPT-OSS-20B (peer) | 2× B300 | CP2 EP2 | 128K / 32K | 105.9 | 39.45% | 41,653 |
| GPT-OSS-20B (all-to-all) | 2× B300 | CP2 EP2 | 128K / 32K | 134.4 | 35.14% | 37,101 |
| [GPT-OSS-120B][inkling] | 2× B300 | CP2 EP2 | 64K / 8K | 138.7 | 34.89% | 33,306 |
| [Qwen3-4B][qwen3] | 1× B300 | — | 64K / 8K | 170.9 | 43.25% | 45,635 |
| [Qwen3-4B FP8][qwen3] | 1× B300 | — | 64K / 8K | 167.5 | 42.23% | 44,554 |
| [Qwen3-8B][qwen3] | 2× B300 | CP2 FSDP2 | 128K / 8K | 207.0 | 45.34% | 28,668 |
| [Qwen3-8B FP8][qwen3] | 2× B300 | CP2 FSDP2 | 128K / 8K | 203.4 | 44.61% | 28,206 |
| [Qwen3.5-4B][hybrid] | 2× B300 | CP2 FSDP2 | 64K / 64K | 101.1 | 30.63% | 26,385 |
| [Qwen3.5-35B-A3B][hybrid] | 2× B300 | CP2 EP2 FSDP2 | 64K / 64K | 157.5 | 20.87% | 20,028 |
| [Qwen4-35B-A3B][runtime] | 2× B300 | CP2 EP2 | 64K / 32K | 209.8 | 17.81% | 26,766 |
| [Inkling 2 Mini][inkling] | 1× B300 | — | 30K / 8K | 256.2 | 24.09% | 24,669 |
| [Inkling 2 Mini][inkling] | 2× B300 | CP2 EP2 | 72K / 8K | 244.5 | 21.24% | 21,752 |
| [Inkling 2 Small][inkling] | 8× B300 | CP8 EP8 | 96K / 8K | 199.4 | 28.91% | 8,494 |

### Whole-layer checkpointing

Use `--activation-checkpointing layer` to trade extra computation for longer
contexts. The 256K Kimi and GLM runs included a single 262,144-token document.
The original DeepSeek Flash checkpoint used variable-length documents
with a 256K cap. The launch example below uses the newer `-1017` release.

| Model | GPUs | Parallelism | Microbatch / context | Peak GiB/GPU | MFU | Tokens/s/GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [DeepSeek V4.1 Flash][deepseek] | 8× B300 | CP8 EP8 | 512K / 256K | 209.8 | 16.37% | 4,782 |
| [DeepSeek V4.1 Flash][deepseek] | 16× GB200 | CP16 EP16 | 512K / 256K | 121.3 | 13.29% | 4,313 |
| [Kimi K3][kimi] | 16× GB200 | CP16 EP16 FSDP16 | 128K / 32K | 145.3 | 16.93% | 896 |
| [Kimi K3.1 Pro][kimi] | 16× GB200 | CP16 EP16 FSDP16 | 256K / 256K | 160.5 | 18.80% | 1,043 |
| [GLM-5.3][kimi] | 8× B300 | CP8 EP8 FSDP8 | 256K / 256K | 246.4 | 15.80% | 1,693 |
| [GLM-5.3-Flash][kimi] | 8× B300 | CP8 EP8 | 256K / 256K | 166.2 | 15.45% | 4,633 |

[qwen3]: https://github.com/modal-labs/loom/pull/3
[inkling]: https://github.com/modal-labs/loom/pull/4
[hybrid]: https://github.com/modal-labs/loom/pull/5
[deepseek]: https://github.com/modal-labs/loom/pull/8
[runtime]: https://github.com/modal-labs/loom/pull/10
[kimi]: https://github.com/modal-labs/loom/pull/11

## Qwen3

LoRA adapts attention, the MLP and the output head by default. To match the
8B runs above, pass `--no-train-unembed` to the SFT example.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3-4b-fp8 --context-length 8192 --microbatch-tokens 65536 --steps 2
```

FP8 presets require pretrained weights, BF16 activations and LoRA. Loom
stores E4M3 weights with one scale per 128×128 block. FSDP shards must align
to 128 rows. Blackwell decodes each projection to BF16. Hopper uses PyTorch
`scaled_mm` for FP8 forward and BF16 for input gradients.

## Hybrid Qwen

Qwen3.5 through Qwen4 train LoRA on the frozen BF16 text decoder. Loom skips
vision and multi-token prediction weights. On MoE models, LoRA covers both
shared and routed experts. The shared expert stays local and routers stay frozen.

Gated DeltaNet carries state across ranks in document order. It uses FlashQLA
for 128-wide BF16 heads on Blackwell and FLA otherwise. FlashQLA compiles
TileLang kernels with NVCC on first use. Both preactivation policies rebuild
the output gate during backward.

Qwen4 uses sparse indexed attention for long prefixes on Blackwell and masked
FA4 for short prefixes and Hopper. Its frozen n-gram table takes **38.15 GiB
of pinned memory per host**. GPUs read only the selected rows.

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --cp 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-35b-a3b --cp 2 --ep 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen4-35b-a3b --cp 2 --ep 2 \
    --context-length 32768 --microbatch-tokens 65536 --steps 2
```

## Inkling 2

Mini and Small use BF16 activations and frozen NVFP4/MXFP8 experts. LoRA
adapts six attention projections and the output head. Keep FSDP at or below EP.
Mini shares its middle 12 layers across three passes and rebuilds recurrent
gates from saved rank-64 intermediates.

Both models apply learned relative bias to the most recent 1,024 tokens.
Blackwell uses FA4 for this window and Hopper uses Triton. Global layers
use FA4 for older keys and merge the two ranges using their log normalizers.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model inkling-2-mini --context-length 8192 --microbatch-tokens 24576 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_train::main \
    --model inkling-2-small --ep 8 --cp 8 \
    --context-length 8192 --microbatch-tokens 98304 --steps 2
```

For 64K documents on Mini, set both caps to 65536. Use `--cp 2 --ep 2` on
two B300s or `--activation-checkpointing layer` on one.

## DeepSeek V4.1 Flash

The [text decoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
requires Blackwell and LoRA. Adapters cover `wq_a`, `wq_b`, `wkv`, `wo_b`,
shared and routed experts, and the output head. The grouped `wo_a` projection,
compressor, indexer, router, mHC and Engram stay frozen.

Loom decodes 32×32 FP8 dense weights to BF16 at load time. Routed experts
use MXFP4 forward and MXFP8 input gradients. Each host shares **189 GiB
of pinned memory** for the MXFP8 Engram tables.

Use the same preset for data preparation and training. The two releases
have different chat templates. Set `LOOM_HF_VOLUME` to a Modal Volume
with the Hugging Face Hub cache at its root.

```bash
export LOOM_HF_VOLUME=your-hf-cache
uv run python -m examples.prepare_data --model deepseek-v4.1-flash-1017 \
    --context-length 131072 --cp 8 --output batch.npz
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model deepseek-v4.1-flash-1017 --weights pretrained --token-file batch.npz \
    --ep 8 --cp 8 --microbatch-tokens 262144 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2
```

For 16 GB200s, use `LOOM_GPU=GB200:16`, `--cp 16` in both commands and
`--ep 16` in the benchmark. Only `modal_bench.py` supports multi-host launches.

## Kimi K3, K3.1 Pro and GLM-5.3

These text decoders require Blackwell and LoRA. K3 uses full gated multi-head
latent attention (MLA) with FA4. K3.1 Pro and both GLMs use sparse MLA.
GLM-5.3 reuses sparse selections across groups of layers. CP gathers compact
KV latents and runs MLA on zigzag queries.

Kimi keeps routed experts in MXFP4 and uses MXFP8 for input gradients.
Use FSDP to shard dense weights. Both GLMs decode 128×128 FP8 blocks to BF16
at load time. Whole-layer checkpointing reuses routing decisions, sparse
indices and the incoming Kimi Delta Attention state where applicable.

Kimi's data preparation runs custom tokenizer code from each
[pinned revision](kimi_k3/checkpoint.py). Use the same preset in both commands.

```bash
export LOOM_HF_VOLUME=your-hf-cache
uv run python -m examples.prepare_data --model kimi-k3.1-pro \
    --context-length 65536 --cp 16 --output kimi.npz
LOOM_GPU=GB200:16 uv run modal run -m modal_bench::main \
    --model kimi-k3.1-pro --weights pretrained --token-file kimi.npz \
    --cp 16 --ep 16 --fsdp 16 --microbatch-tokens 65536 \
    --activation-checkpointing layer --lr 1e-4 --warmup 1 --steps 2
```

For a single 256K sequence, supply a token file with a document that long.
ShareGPT may run out of long conversations. Use the parallelism in the
[whole-layer table](#whole-layer-checkpointing) and set `--microbatch-tokens 262144`.

K3.1 Pro ran close to GPU capacity at 256K. When layer inputs exceed 8 GiB
per GPU, Loom keeps residual block boundaries on the GPU and offloads other
layer inputs. At 256K, allow at least **19 GiB of pinned host memory per GPU**
for these inputs, plus allocator overhead.
