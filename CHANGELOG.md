# Loom Release Notes

## Latest

### 0.4.2 (2026-12-28)

**Full fine-tuning**

On 8x B300, GPT-OSS-120B used 197.5 GiB/GPU of peak allocated memory with
MXFP8 weights and BF16 AdamW moments, down from 234.2 GiB/GPU in 0.4.1.
Throughput was nearly unchanged at 17,391 vs. 17,487 tokens/s/GPU.

- Loom now accumulates parameter gradients in FP32. On Blackwell, MXFP8
  training keeps eligible weights packed between steps and reuses them for
  forward and backward without a separate BF16 copy.
- AdamW uses FP32 moments by default. Set `--optimizer-moment-dtype bf16`
  to store both moments in BF16 with stochastic rounding.
- Use `--optimizer muon` or `MuonAdamWConfig()` for distributed Muon on
  hidden projections and expert matrices. AdamW updates the remaining
  parameters. Both share one learning rate through RMS matching.
- A fused CuTe kernel for QKV short convolution sped up GLM-5.3-Flash
  full fine-tuning by 6.15% at 256K context on 32x GB200. LoRA uses the
  same kernel on Hopper and Blackwell.

**Upgrading from 0.4.1**

- The `mxfp8_a2a` option was removed. Use `--fsdp-reduce-scatter bf16_a2a`
  to stochastically round matrix gradients to BF16 for all-to-all exchange
  and sum them in FP32. Omit the flag for FP32 throughout.
- MXFP8 training requires FSDP and ZeRO-1 shards to preserve complete 32×32
  tiles. Loom now reports incompatible layouts at startup.
- In `loom.optimizer`, `MasterAdamW` and `adam_state` are now `AdamW` and
  `optimizer_state`. `TrainingState` still supports `torch.optim.AdamW` but
  no longer supports `torch.optim.Adam`.
- For custom MoE layers, move precision settings from `MoEWorkspace` to
  `build_moe_plan(forward_dtype=..., activation_format=...)`.

### 0.4.1 (2026-12-27)

- Loom now supports LoRA training for Amazon Ergo, measuring 29% MFU, 1,792
  tokens/s/GPU on 8x B300 at 256K context.
- We wrote our own deterministic sparse attention kernels and integrated
  FlashTopK selection for GLM-5.3/5.4, DeepSeek V4.1, Kimi K3.1, Mistral 5, and
  Qwen4. Most models get 10-23% improved throughput across LoRA and FFT.

### 0.4.0 (2026-12-25)

This version removes about 4,000 lines of production code and improves numerics.

**Numerics changes**

- GLM-5.4 is better aligned with the base model's quantization. Dense MLPs,
  shared experts and eligible attention projections now keep their MXFP8
  checkpoint weights. The sparse indexer scores FP8 queries and keys with FP32
  head weights.
- The MXFP8 scale threshold changed from 464 to 448, matching several reference
  implementations.
- All MoE models now sum weighted expert outputs in the router's top-k order
  using FP32 and round once. We removed the legacy fallback that summed in BF16
  by expert ID to match Hugging Face.
- Local and expert-parallel MoE layers now share the same fused projections. All
  EP paths use a simpler pull-and-scatter strategy similar to
  [Dist-MoE](https://github.com/meta-pytorch/dist_moe) and
  [MoK](https://github.com/cursor/mixture-of-kittens). Each GPU pulls inputs
  over NVLink and scatters outputs and input gradients back to the token owners.

**Low-level APIs**

- `Linear` now handles dense, block FP8 and MXFP8 projections. `ExpertBank`
  replaces model-specific expert classes. Both use `weight_format` to select how
  weights are stored.
- `BlockScaledTensor` can now quantize and dequantize weights. It can also
  convert and transpose packed weights without creating a dense copy.
- Direct model calls now take `layout=TokenLayout(documents, cp)` in place of
  `packed=` and `context_parallel=`. The `Trainer` API is unchanged.

**Upgrading from 0.3.4**

- To restore a full GLM-5.4 training checkpoint, use the original MXFP8 blocks
  and scales for newly packed projections.
- In full Inkling 2 checkpoints, rename `w13_weight_*` to `gate_up_proj_*` and
  `w2_weight_*` to `down_proj_*`. Standalone LoRA adapters need no migration for
  either model.

## 0.3

### 0.3.4 (2026-12-24)

- Loom supports GLM-5.4 LoRA training. It runs at 256K context on 8x B300, with
  CP8 EP8 FSDP8 at 18.2% MFU.
- GLM-5.3 and GLM-5.3-Flash LoRA training no longer dequantize routed experts to
  BF16 at load time, saving 646 GiB and 268 GiB of HBM respectively.
- We also included a couple numerics fixes: round Kimi K3 FP32 convolution taps
  like SGLang/FLA, and fix numerics edge cases for Inkling 2 discovered in a
  trainer-sampler KL0 prototype.

### 0.3.3 (2026-12-23)

- We fixed a batch invariance violation introduced in 0.3.2 when we added
  MXFP8 activations for GPT-OSS. Repacking documents could change the
  MXFP8 activation scales.
- Loom now has expanded batch-invariance coverage, with bitwise tests for
  single-token batches and full fine-tuning. These tests helped us find and
  fix two batch-invariance bugs in GLM-5.3 Flash full fine-tuning.
- With a [180-line patch to SGLang 1.0.0](https://gist.github.com/ekzhang/9db1eaca30e6c307996818fc63cbac69),
  we verified KL0 for GPT-OSS-120B on a single NVIDIA B300 (Blackwell).
  Across 128 requests and 16,384 generated tokens, Loom and SGLang produced
  bitwise-identical logits and sampled-token logprobs.
- `Trainer.forward()` now replays the MoE CUDA graphs previously used
  only by `Trainer.forward_backward()`.

### 0.3.2 (2026-12-23)

- Added `inkling-2-mini-base` and four Qwen3.5 Base presets
  (`qwen3.5-0.8b-base`, `qwen3.5-2b-base`, `qwen3.5-4b-base` and
  `qwen3.5-35b-a3b-base`).
- GPT-OSS-20B and 120B now use MXFP4 weights and MXFP8 activations
  (W4A8) for routed experts during LoRA training on Blackwell instead of
  W4A4. This aligns their recipe with inference serving.
- Remove `expert_weights` from `build_model()` and `expert_compute` from
  `TrainingConfig()`. These were legacy options that only affected GPT-OSS.

### 0.3.1 (2026-12-23)

- MoE CUDA graphs now use 1,024-token buckets for both LoRA and full
  fine-tuning. Previously, full fine-tuning and some single-GPU LoRA would
  repeatedly capture graphs on different microbatch lengths.
  Multi-LoRA EP was already correct and is unaffected by this fix.
- DeepSeek V4.1 Flash, Flash-1017 and Flash-1214 now use MXFP4 weights
  and MXFP8 activations (W4A8) for routed experts, following the
  recommended serving quantization. Input gradients still use MXFP8.
- New expert LoRA adapters initialize all per-expert factors to zero.
  Training one expert no longer changes the output of experts that have
  never received a token.

  | Matrix   | Ownership  | Before | After      |
  | -------- | ---------- | ------ | ---------- |
  | `gate_A` | Shared     | Random | Random     |
  | `gate_B` | Per expert | Zero   | Zero       |
  | `up_A`   | Shared     | Random | Random     |
  | `up_B`   | Per expert | Zero   | Zero       |
  | `down_A` | Per expert | Random | **Zero**   |
  | `down_B` | Shared     | Zero   | **Random** |

### 0.3.0 (2026-12-21)

**Trainer APIs and chunked loss functions**

- We rewrote `Trainer.forward` and `Trainer.forward_backward` to share the
  same API. Both take a `Microbatch` and return a `MicrobatchResult` with
  the loss, target log probabilities and custom metrics in input order.
  Only `forward_backward` accumulates gradients.
- Pass `Microbatch.target_ids` to score one or more candidates at each input
  position. Use `loom.IGNORE_INDEX` for missing candidates. Backpropagation
  is faster for large candidate sets.
- Both methods accept [`chunk_loss_fn`](README.md#targets-and-custom-losses).
  Loom sums the loss across chunks. In this weighted cross-entropy example,
  `chunk.gather` selects the weights for the current chunk's targets.

  ```python
  def weighted_ce(chunk):
      losses = -chunk.gather(weights) * chunk.logprobs
      return losses.masked_fill(~chunk.mask, 0).sum()

  result = trainer.forward_backward(batch, chunk_loss_fn=weighted_ce)
  ```

**LoRA and distributed training**

- Select attention projections per adapter with `LoRAConfig.attn_targets`.
  Use `max_lora_config` to limit the rank and projections available to
  dynamic adapters.
- You can now capture and restore a LoRA adapter in memory with
  `capture_adapter()` and `restore_adapter()`, optionally including its
  optimizer state.
- Independent data replicas can process different numbers of microbatches,
  including zero, before a shared optimizer step. AdamW skips adapters with
  no valid targets across all replicas.
- Full fine-tuning now shards optimizer state across replicas with ZeRO-1
  and uses stochastic rounding for BF16 gradients.
  Use `--offload-optimizer-state 0.5` to keep about half
  the FP32 master weights and AdamW moments in host memory.

**Models and performance**

- Train Muse Glimmer 1.5 with LoRA or full fine-tuning of the text model.
- LoRA now covers routed experts in Inkling 2 and Mistral 5. Kimi K3 and
  K3.1 Pro use W4A8 for routed experts.
- Mistral 5 LoRA and MXFP8 expert training are faster. MoE layers share
  buffers to reduce memory use, and layer offload prefetches inputs during
  the backward pass.

**Upgrading from 0.2.0**

- `Trainer` no longer accepts custom batches via `forward_fn`. Pass a
  `Microbatch` to `forward` or `forward_backward` and migrate `loss_fn`
  callbacks to `chunk_loss_fn`.
- For reproducible stochastic rounding, set `Microbatch.sr_seed` in place
  of `loom.SeedGenerator`.
- Remove `fsdp_all_gather` and `--fsdp-all-gather`. Loom gathers weights in
  their stored dtype. Remove `--no-offload-optimizer-state` from commands
  since offload is disabled by default.
- You cannot resume 0.2.0 training checkpoints directly if they use dense
  GPT-OSS weights or dynamic LoRA slots. The expert weight layout and the
  saved slot configuration changed. Miles also needs `run_seed` in
  `meta.json` to restore the random seed.
- Older Mistral 5 PEFT adapters with MLP weights lack the routed expert
  weights now required by `train_mlp=True`.

## 0.2

### 0.2.0 (2026-12-18)

- Train LoRA adapters for Mistral 5
  [Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and
  [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
  on Blackwell with `mistral-5-{nano,flash}-preview`. Both presets support text and images.
- Use `--lora-rank 0` for full fine-tuning of Qwen4-35B-A3B. The attention
  indexers and n-gram embedding table stay frozen.
- DeepSeek V4.1 Flash attention LoRA now adapts the grouped `wo_a` projection.
- MoE layers use less memory for saved activations during full fine-tuning
  and multi-LoRA training. With expert parallelism, experts on the same GPU
  can share reads of a token's input and output gradient.

## 0.1

### 0.1.0 (2026-12-17)

Initial release, with support for LoRA training of:

- GPT-OSS
- Qwen3
- Qwen3.5-3.8
- Qwen4
- Inkling
- DeepSeek V4.1
- GLM-5.3
- GLM-5.3-Flash
- Kimi K2.6 NVFP4
- Kimi K3

Some models also have full fine-tuning support as well.
