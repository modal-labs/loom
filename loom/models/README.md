# Supported models

Pass a preset name to `--model` or [`build_model`](factory.py).

| Architecture | Presets | Checkpoint context limit |
| --- | --- | ---: |
| [GPT-OSS](gpt_oss/) | `gpt-oss-20b` (default), `gpt-oss-120b` | 131,072 |
| [Qwen3](qwen3/) | `qwen3-4b`, `qwen3-8b`, `qwen3-4b-fp8`, `qwen3-8b-fp8` | 40,960 |
| [Qwen3.5 dense](qwen3_5/) | `qwen3.5-{0.8b,2b,4b,9b,9b-base,27b}`, `qwen3.6-27b`, `qwen3.8-27b` | 262,144 |
| [Qwen3.5 MoE](qwen3_5/) | `qwen3.5-{35b-a3b,122b-a10b,397b-a17b}`, `qwen3.6-35b-a3b` | 262,144 |
| [Qwen4 MoE](qwen4/) | `qwen4-35b-a3b` | 1,048,576 |
| [Inkling 2](inkling2/) | `inkling-2-mini`, `inkling-2-small` | 1,048,576 |
| [DeepSeek V4.1 Flash](deepseek_v41/) | `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017` | 1,048,576 |
| [Kimi K3](kimi_k3/) | `kimi-k3`, `kimi-k3.1-pro` | 1,048,576 |
| [GLM-5.3](glm5/) | `glm-5.3`, `glm-5.3-flash` | 1,048,576 |

CP always uses per-document zigzag. Loom pads each document to a multiple
of twice the CP degree and gives each rank an early and a late chunk.
Decoders that need adjacent tokens restore their order internally with
variable-size all-to-all. CP works without NVLink.

## Qwen3

Qwen3 is dense. Leave EP at 1. To adapt the seven attention and MLP projections, freeze the output head.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3-4b-fp8 --no-train-unembed --context-length 8192 --steps 2
```

The FP8 presets require pretrained weights, BF16 activations and LoRA. Loom stores E4M3 weights with one scale per 128×128 block. FSDP shards must align to 128 rows.

Blackwell decodes each projection to BF16 for forward and backward. Hopper uses PyTorch `scaled_mm` for FP8 forward and BF16 for input gradients.

## Hybrid Qwen

These presets train LoRA adapters on the frozen BF16 text decoder. Vision and multi-token prediction weights are skipped. Use `--weights pretrained` with the benchmark. The SFT example loads the pinned checkpoint automatically.

The decoder keeps the residual stream in document order. Only full attention exchanges its inputs and outputs to run in zigzag order. Gated DeltaNet carries state across ranks within each document. It uses FlashQLA for 128-wide BF16 heads on Blackwell and FLA otherwise. The first FlashQLA run compiles TileLang kernels with NVCC.

Leave EP at 1 for dense models. Both preactivation policies save the SwiGLU inputs and rebuild the Gated DeltaNet output gate. Use `--activation-checkpointing layer` for lower memory use.

On MoE models, EP distributes routed experts. The shared expert stays local. LoRA covers both, with frozen routers and shared outer factors for routed experts.

Qwen4 uses parallel residual streams and indexed attention. Blackwell and Hopper use masked FA4. Queries stay on their original ranks. CP gathers the visible key and value prefixes.

Qwen4-35B-A3B shares **38.15 GiB of pinned memory per host** for its frozen BF16 n-gram table. Each GPU reads only the selected rows. FSDP and DDP leave the table on the host.

The table lists checkpoint limits. GPU memory and parallelism determine the practical training limit.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model qwen3.5-4b --context-length 8192 --microbatch-tokens 32768 --steps 2

LOOM_GPU=B300:2 uv run modal run -m modal_train::main \
    --model qwen3.5-35b-a3b --cp 2 --ep 2 --fsdp 2 \
    --context-length 65536 --microbatch-tokens 65536 --steps 2

LOOM_GPU=B300:4 uv run modal run -m modal_train::main \
    --model qwen4-35b-a3b --cp 4 --ep 4 \
    --context-length 8192 --microbatch-tokens 131072 --steps 2
```

## Inkling 2

Both text decoders use pretrained weights, BF16 activations and frozen NVFP4/MXFP8 experts. LoRA targets the six attention projections and the output head. Mini shares the middle 12 layers across three passes.

Inkling converts to contiguous token ranges once around the decoder for its recurrent controllers. With CP8, a 131,072-token microbatch uses 16,384 tokens per GPU. Keep FSDP at or below EP.

Packed Blackwell runs use FA4 with a learned relative bias for the most recent 1,024 tokens. Hopper uses Triton for this window. Global layers use FA4 for older keys and merge both ranges using their log normalizers.

Both `preact_mxfp8` (default) and `preact_bf16` save expert preactivations and recompute SwiGLU without replaying attention or its projections. Mini rebuilds its recurrent gates from saved rank-64 intermediates. Use `layer` to replay the whole layer and reduce memory use.

```bash
LOOM_GPU=B300 uv run modal run -m modal_train::main \
    --model inkling-2-mini --context-length 8192 --microbatch-tokens 24576 --steps 2

LOOM_GPU=B300:8 uv run modal run -m modal_train::main \
    --model inkling-2-small --ep 8 --cp 8 \
    --context-length 8192 --microbatch-tokens 131072 --steps 2
```

For a 65,536-token Mini sequence, set both `--context-length` and `--microbatch-tokens` to 65536. Use `--cp 2 --ep 2` on two B300s or `--activation-checkpointing layer` on one.

To allow Small sequences up to 131,072 tokens, set `--context-length 131072` in the eight-GPU example.

For benchmarks, pass `--weights pretrained`. The checkpoint sets the expert formats.

## DeepSeek V4.1 Flash

The [pretrained text decoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
requires Blackwell and LoRA. Adapters cover `wq_a`, `wq_b`, `wkv`, `wo_b`, shared
and routed experts, and the output head. The grouped `wo_a` projection, compressor,
indexer, router, mHC and Engram stay frozen. Loom skips vision and prediction heads.

Loom decodes 32×32 FP8 dense weights to BF16 at load time. Routed experts use
native MXFP4 forward and MXFP8 input gradients. The default `preact_mxfp8` saves
gate/up preactivations. The decoder restores document order once for compression,
n-grams and sliding windows. CP exchanges a window prefix and gathers shared
latents. Packed documents keep separate position, index and n-gram histories.

Each host shares one set of pinned MXFP8 Engram tables (189 GiB). Set
`LOOM_HF_VOLUME` to a Modal Volume with the pinned Hugging Face Hub snapshot
at the cache root. The same unpadded ShareGPT batch works across CP sizes.

```bash
uv run python -m examples.prepare_data --model deepseek-v4.1-flash-1017 \
    --context-length 131072 --output batch.npz

export LOOM_HF_VOLUME=your-hf-cache
LOOM_GPU=B300:8 uv run modal run -m modal_bench::main \
    --model deepseek-v4.1-flash-1017 --weights pretrained --token-file batch.npz \
    --ep 8 --cp 8 --microbatch-tokens 262144 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2

LOOM_GPU=GB200:16 uv run modal run -m modal_bench::main \
    --model deepseek-v4.1-flash-1017 --weights pretrained --token-file batch.npz \
    --ep 16 --cp 16 --microbatch-tokens 262144 --activation-checkpointing layer \
    --lr 1e-4 --warmup 1 --steps 2
```

Use the same preset for data preparation and training. The two releases have
different chat templates.

The GB200 benchmark launches four hosts on one NVLink fabric. The multi-host
launcher is available in `modal_bench.py` only.

## Kimi K3, K3.1 Pro and GLM-5.3

These presets train LoRA on the frozen text decoder and require Blackwell. EP
distributes routed experts. K3 uses full gated multi-head latent attention
(MLA) with FA4. K3.1 Pro and both GLMs use sparse MLA. CP gathers compact
KV latents and runs attention on zigzag queries. Kimi and GLM-5.3-Flash
keep the residual stream in document order for Kimi Delta Attention and
redistribute only the MLA inputs and outputs.

Kimi keeps the routed experts in MXFP4 and uses MXFP8 for their input gradients.
Use FSDP to shard the dense weights. Both GLM presets decode the checkpoint's
128×128 FP8 blocks to BF16 at load time. GLM-5.3 shares sparse selections across
groups of layers.

The default `preact_mxfp8` saves compact feed-forward preactivations. Use
`layer` for long microbatches. Layer replay reuses expert and attention indices
and the incoming Kimi Delta Attention state.

Prepare the batch with the same preset you plan to train. Kimi's data preparation
runs the custom tokenizer code from each [pinned revision](kimi_k3/checkpoint.py).
Set `LOOM_HF_VOLUME` to a Modal Volume containing the Hugging Face Hub cache.

```bash
export LOOM_HF_VOLUME=your-hf-cache
uv run python -m examples.prepare_data --model kimi-k3.1-pro \
    --context-length 65536 --output kimi.npz
LOOM_GPU=GB200:16 uv run modal run -m modal_bench::main \
    --model kimi-k3.1-pro --weights pretrained --token-file kimi.npz \
    --cp 16 --ep 16 --fsdp 16 --microbatch-tokens 65536 \
    --activation-checkpointing layer --lr 1e-4 --warmup 1 --steps 2
```

For K3, use `--model kimi-k3` in both commands. Start with
`--context-length 32768` for data preparation and `--microbatch-tokens 131072`
for the benchmark.

For GLM-5.3 on eight B300s, use `--cp 8 --ep 8 --fsdp 4 --microbatch-tokens 131072`
with `layer`. For GLM-5.3-Flash, use `--cp 8 --ep 8 --microbatch-tokens 65536`
with the default checkpointing policy.

For a single 262,144-token sequence, use a token file containing a document
that long and set `--microbatch-tokens 262144 --activation-checkpointing layer`.
Both GLMs fit on eight B300s with `--cp 8 --ep 8`. Add `--fsdp 8` for GLM-5.3.
The ShareGPT corpus may run out of sufficiently long conversations.

For K3.1 Pro, keep `--cp 16 --ep 16 --fsdp 16` on 16 GB200s. When the layer inputs
exceed 8 GiB per GPU in total, `layer` keeps residual block boundaries on the GPU
and saves the other inputs in pinned host memory. At 256K, budget at least
19 GiB of host memory per GPU for these inputs, plus allocator overhead.
