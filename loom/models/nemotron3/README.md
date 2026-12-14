# Nemotron 3 training performance

## Packed 64K LoRA training

Each optimizer step trained on 30 ShareGPT conversation prefixes, ranging from 693 to 63,965 real tokens. Loom packed the 1,045,499 input tokens into 21 microbatches with a cap of 65,536 tokens per context-parallel group. Each document kept its own causal boundary. [Dataset revision](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)

| Model | B300s | CP / EP / FSDP | Checkpointing | Microbatch cap | Peak GiB/GPU | Step MFU | Input tokens/s/GPU | $/M training tokens | Gross $/GPU-hr | Rank 0 trace |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---|
| Nano 4B | 2 | 2 / 1 / 2 | `preact_mxfp8` | 65,536 | 92.8 | 31.94% | 35,765 | $0.737 (proxy) | $94.89 (proxy) | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-hBl-VQQr4rBe) |
| Nano 30B-A3B | 2 | 2 / 2 / 2 | `preact_mxfp8` | 65,536 | 130.3 | 28.04% | 31,717 | $0.40 | $45.67 | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-fM_hT3CbYam4) |
| Super 120B-A12B | 4 | 4 / 4 / 4 | `preact_mxfp8` | 65,536 | 169.3 | 19.66% | 7,418 | $1.276 | $34.08 | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-NmIcbu83iOJH) |

The runs used NVIDIA's pretrained BF16 checkpoints, rank-32 LoRA on all supported projections, a combined output head in chunks of 4,096 tokens, and AdamW at a learning rate of 0.0001. Each run warmed up for one update, then timed two updates on the same batch. Throughput counts real input tokens over the full step, including the optimizer. Peak memory is the largest PyTorch allocation high-water mark across ranks during the timed updates. Step MFU counts useful model matrix multiply-adds at two FLOPs each against 2.25 dense BF16 PFLOP/s per B300.

Ultra exhausted GPU memory on eight B300s with `preact_mxfp8` at the same 65,536-token cap. A routed expert projection on rank 2 requested another 1.71 GiB. [Modal run](https://modal.com/apps/modal-labs/main/ap-ZHTAAAY3kl8bLeyJ6i6zW7)

Gross revenue assumes continuous training at the measured throughput. Multiply input tokens/s/GPU by 3,600 and the price per million training tokens, then divide by one million. The December 14, 2026 prices use Nucleus's 64K Nano 30B rate and Tinker's discounted 64K Super rate. Nano 4B uses Tinker's 64K Qwen3.5-4B price as a dense hybrid 4B proxy. [Nucleus pricing](https://nucleus-ai.io/pricing) · [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

### Where the GPU time goes

The traces capture a separate training update after timing. Each percentage refers to the sum of rank-zero CUDA kernel durations across streams. Overlapping kernels each contribute their own duration.

- **Nano 4B.** Two FlashAttention backward kernels consumed 12.7% of kernel time. Mamba's `chunk_bwd_kernel_dqkwg` took 8.1%, and its forward and backward chunk-state recurrences (`_carry` and `_carry_grad`) took another 8.4%.
- **Nano 30B-A3B.** Two FlashAttention backward kernels consumed 12.5% and the two largest grouped expert GEMMs took 12.1%. The expert-parallel output reduction (`_pull_sum`) took 4.5%.
- **Super 120B-A12B.** The two largest grouped expert GEMMs consumed 15.3%. NCCL kernels took 12.4%, including 8.4% in ring all-gather. Peer expert output reduction (`_pull_sum`) took another 5.3%.

### Reproduce the Nano 30B run

The MoE token file used seed 42 and reserved 32-token document alignment during generation so the same sample could be replayed at several CP degrees. For Nano 4B, generate with its own preset and `--cp 2`. The runs loaded pretrained weights from the read-only Modal Volume `loom-pretrained-hf`. Set `LOOM_HF_VOLUME` to your own volume containing the Hugging Face cache when replaying elsewhere.

```bash
uv run python -m examples.prepare_data --model nemotron3-nano-30b-a3b \
    --context-length 65536 --batch-tokens 1048576 --cp 16 --seed 42 \
    --output nemotron.npz

LOOM_GPU=B300:2 LOOM_HF_VOLUME=loom-pretrained-hf uv run modal run -m modal_bench::main \
    --model nemotron3-nano-30b-a3b --weights pretrained --token-file nemotron.npz \
    --cp 2 --ep 2 --fsdp 2 --microbatch-tokens 65536 --seq-len 65536 \
    --activation-checkpointing preact_mxfp8 --head-backend combined --head-chunk-size 4096 \
    --lora-rank 32 --lr 1e-4 --warmup 1 --steps 2 --output nano.json --trace-dir traces/nano
```

## One 262,144-token document

Each run trained on the first 262,144 tokens of *War and Peace* after the Gutenberg header. The native checkpoint tokenizers produced identical token IDs with special tokens disabled. Each update used one full-length microbatch, zero padding and 262,143 next-token targets. The BF16 weights, rank-32 LoRA targets, output-head chunk size and optimizer settings match the packed runs. [Source text](https://www.gutenberg.org/ebooks/2600)

| Model | B300s | CP / EP / FSDP | Checkpointing | Tokens/microbatch | Peak GiB/GPU | Step MFU | Input tokens/s/GPU | $/M training tokens | Gross $/GPU-hr | Rank 0 trace |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---|
| Nano 4B | 4 | 4 / 1 / 4 | `layer` | 262,144 | 41.9 | 31.11% | 14,933 | $1.34 (proxy) | $72.04 (proxy) | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-A_mPNTebCeWR) |
| Nano 30B-A3B | 4 | 4 / 4 / 4 | `layer` | 262,144 | 47.3 | 28.88% | 12,490 | $0.80 (proxy) | $35.97 (proxy) | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-buo2rfj2nIIq) |
| Super 120B-A12B | 4 | 4 / 4 / 4 | `layer` | 262,144 | 152.5 | 23.73% | 5,211 | $2.32 | $43.52 | [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-JmPKxtBqHrxz) |

The 256K prices use Tinker's discounted Nemotron 3 Super training rate and two proxies at the same context length. Nano 4B uses Qwen3.5-4B, and Nano 30B uses the discounted Nemotron 3.5 Lightning 30B-A3B rate. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

| Model | Loss on timed updates 1 → 2 | FlashAttention forward, % of kernel time | FlashAttention backward, % of kernel time |
|---|---:|---:|---:|
| Nano 4B | 6.9310 → 6.2893 | 19.4% | 32.0% |
| Nano 30B-A3B | 2.3076 → 2.2778 | 20.3% | 34.2% |
| Super 120B-A12B | 1.9923 → 1.7973 | 11.3% | 18.8% |

FlashAttention accounted for over half of rank-zero kernel time on both Nano models at full context. On Super, the two largest grouped expert GEMMs took another 11.6%.
