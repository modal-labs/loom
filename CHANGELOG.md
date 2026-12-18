# Loom Release Notes

## Latest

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

#### Upgrading from 0.1.0

- DeepSeek V4.1 attention adapters from 0.1.0 lack the `wo_a` target and
  weights. Continue using 0.1.0 for those adapters until you migrate them.
- Remove `--expert-compute` from training and benchmark commands and
  `--expert-weights` from benchmarks. Loom selects the expert format for
  the model and GPU. In benchmark JSON, read `expert_compute` for the actual
  format. Loom no longer reports `requested_expert_compute`.
- Replace `MoEActivation.GPT_OSS` with `MoEActivation.CLIPPED_SWIGLU` and
  the activation string `"gpt_oss"` with `"clipped_swiglu"`.
- If you import internal kernels directly, update paths for the
  [reorganized attention, MoE, activation and residual kernels](https://github.com/modal-labs/loom/pull/90).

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
