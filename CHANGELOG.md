# Loom Release Notes

## Latest

### Unreleased

- Loom has support for Mistral 5 (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `mistralai/NemoChonk-Flash-422B-A24B-Preview`)
- You can do full fine-tuning for Qwen4-35B-A3B.
- Training reduces MoE activation memory for full fine-tuning and LoRA (avoid extra storage for backward).
- The MoE EP kernel now deduplicates expert peer reads for X and dY dispatch in EP.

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
