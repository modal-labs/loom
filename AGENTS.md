## Development

- Format code with `ruff format` and lint with `ruff check`.
- Type check code with `ty`.
- On release, update `pyproject.toml` and `uv.lock` with the new version. Then,
  create a new `CHANGELOG.md` section, and submit a PR.

## Guidelines

- Prefer `from __future__ import annotations` instead of quoted type annotations.
- Try to keep code in `loom.kernels` and `loom.layers` as clean as possible so
  many models can use it, and future optimizations may generalize.
- Do not use overly specific conditional optimizations, like specializing a
  kernel code path for one exact model's shape on your GPU:
  ```python
  if hidden == 6144 and topk == 8 and mix.shared.size(0) == 8 and rank in (16, 32):
  ```
  These hacks hurt long-term maintainability. Instead, aim for general tuning
  heuristics that apply across a range of shapes.

## Onboarding models

- All new models should support EP, CP, FSDP. Especially CP helps fit more
  tokens per microbatch, which enables long-context training (64k, 256k) without
  activations OOM.
- Activation checkpointing improves MFU. Layer-wise checkpointing is
  straightforward. `preact` checkpointing is default and should save before
  activation in MoE and MLP, as well as any other bottlenecks on a case-by-case
  basis, like Inkling 2 Mini's recurrent controller.
- In `preact_*` modes, choose what to save based on memory and replay cost
  across the whole model. Recompute large, cheap intermediates and keep small,
  expensive ones. Replay GEMMs or distributed operations only when doing so
  saves substantial memory.
- When onboarding a new model, include details in a table for parallelism
  configs with: microbatch size (context length), peak GPU memory, MFU, tokens
  per second per GPU, and revenue $/GPU-hr at market price.
- Use Perfetto traces to find bottlenecks.

## Model architecture decisions

- LoRA training should be supported for attention, MLP/experts, and unembed.
  `LoRAConfig` controls which ones are enabled.
- Frozen n-gram embeddings (Qwen4 PLE, DeepSeek Engram) should be offloaded to
  pinned host DRAM, one shared copy per host.
- Head sharding is not ideal, try to keep context parallelism.

## Numerics requirements

All models must satisfy two main properties:

1. **Bitwise determinism:** Given a trainer and fixed microbatch, running a
   forward-backward should return the exact same bitwise gradients, and
   optimizer steps should replay bitwise. This requirement originally is from
   pretraining, but it's also useful for debugging kernels more generally. It
   would show up in single-tenant SFT with fixed batches.
2. **Batch invariance (KL0):** On the _forward pass_ only, output logits should
   for a document should be invariant to any other documents or LoRA adapters in
   the batch. For example: turn off split-K for consistent reduction order, and
   set serial blocks in recurrent layers.

Batch invariance allows us to target KL0, or zero train-sampler mismatch. It's
not _sufficient_ though, and Loom needs to be part of a combined system with
batch-invariant samplers to achieve KL0.

Numerical strictness costs less than 5% overhead with the right kernels. Loom
does not offer a "lax" numerics mode. It's much easier to add lax numerics than
it is to keep things exact.
