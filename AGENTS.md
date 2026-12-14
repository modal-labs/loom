## Development

- Format code with `ruff format` and lint with `ruff check`.
- Type check code with `ty`.

## Guidelines

- Prefer `from __future__ import annotations` instead of quoted type annotations.
- Try to keep code in `loom.kernels` and `loom.layers` as clean as possible so
  many models can use it, and future optimizations may generalize.

## Onboarding models

- All new models should support EP, CP, FSDP. Especially CP helps fit more
  tokens per microbatch, which enables long-context training (64k, 256k) without
  activations OOM.
- Activation checkpointing improves MFU. Layer-wise checkpointing is
  straightforward. `preact` checkpointing is default and should save before
  activation in MoE and MLP, as well as any other bottlenecks on a case-by-case
  basis, like Inkling 2 Mini's recurrent controller.
- When making onboarding a new model, include details in a table for parallelism
  configs with: microbatch size (context length), peak GPU memory, MFU, tokens
  per second per GPU, and revenue $/GPU-hr at market price.
- Use Perfetto traces to find bottlenecks.

## Model architecture decisions

- Frozen n-gram embeddings (Qwen4 PLE, DeepSeek Engram) should be offloaded to
  pinned host DRAM, one shared copy per host.
- Head sharding is not ideal, try to keep context parallelism.
