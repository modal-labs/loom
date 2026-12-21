# Loom Release Notes

## Latest

### 0.3.0 (2026-12-21)

**Trainer APIs and chunked loss functions**

- We rewrote `Trainer.forward` and `Trainer.forward_backward` to share the
  same API. Both take a `Microbatch` and return a `MicrobatchResult` with
  the loss, target log probabilities and custom metrics in input order.
- Both methods accept [`chunk_loss_fn`](README.md#targets-and-custom-losses).
  Your loss function receives logits and target log probabilities for one
  chunk at a time and returns a sum for that chunk.
- Pass `Microbatch.target_ids` to score one or more candidates at each input
  position. Use `loom.IGNORE_INDEX` for missing candidates. Backpropagation
  is faster for large candidate sets.

This example gives the prediction for `40` twice the weight of the others.
With `head_chunk_size=2`, Loom calls `weighted_ce` first for `20` and `30`,
then for `40`. `chunk.gather` picks the matching weights each time.

```python
import torch
from loom import Microbatch, Trainer, TrainingConfig

device = next(model.parameters()).device
batch = Microbatch(
    input_ids=torch.tensor([[10, 20, 30]], device=device),
    target_ids=torch.tensor([[20, 30, 40]], device=device),
)
weights = torch.tensor([[1.0, 1.0, 2.0]], device=device)

def weighted_ce(chunk):
    losses = -chunk.gather(weights) * chunk.logprobs
    return losses.masked_fill(~chunk.mask, 0).sum()

with Trainer(model, TrainingConfig(head_chunk_size=2)) as trainer:
    result = trainer.forward_backward(batch, chunk_loss_fn=weighted_ce)
```

To evaluate the same loss without accumulating gradients, call
`trainer.forward(batch, chunk_loss_fn=weighted_ce)`. Either way, `result.loss`
sums both chunks and `result.logprobs[0, 2]` is the log probability of `40`.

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
