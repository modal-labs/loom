## Development

- Format code with `ruff format` and lint with `ruff check`.
- Type check code with `ty`.

## Guidelines

- Prefer `from __future__ import annotations` instead of quoted type annotations.
- Try to keep code in `loom.kernels` and `loom.layers` as clean as possible so
  many models can use it, and future optimizations may generalize.
