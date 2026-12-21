"""Benchmark selected log probabilities on the current GPU.

Run with python -m examples.benchmark_logprobs from a Loom checkout.
"""

from __future__ import annotations

import argparse

import torch
from triton.testing import do_bench

from loom import logprobs_extract
from loom.engine import _deterministic_training


@_deterministic_training()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--vocab", type=int, default=128256)
    parser.add_argument("--choices", type=int, nargs="+", default=[1, 3, 32, 256, 1024])
    args = parser.parse_args()
    torch.manual_seed(47)
    x = torch.randn(args.rows, args.vocab, device="cuda", requires_grad=True)
    print(torch.cuda.get_device_name(), "logits", tuple(x.shape))
    print("choices    forward ms    backward ms")
    for k in args.choices:
        ids = torch.randint(args.vocab, (args.rows, k), device=x.device)
        if k > 1:
            ids[:, -1] = ids[:, 0]
        scores = logprobs_extract(x, ids)
        weights = torch.randn_like(scores)
        forward = do_bench(lambda: logprobs_extract(x, ids), return_mode="median")
        backward = do_bench(
            lambda: torch.autograd.grad(scores, x, weights, retain_graph=True),
            return_mode="median",
        )
        print(f"{k:7d} {forward:13.3f} {backward:14.3f}", flush=True)


if __name__ == "__main__":
    main()
