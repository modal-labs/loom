# Train with Miles

Loom provides an integration with the [Miles](https://miles.radixark.com/docs) RL framework, supporting both multi-LoRA training and full fine-tuning.

Install Loom in the Miles environment on the Ray driver and workers. The wheel includes [`loom_miles`](loom_miles/). Add the [Miles checkout](https://github.com/radixark/miles/tree/43fc1b7e1ae493f3cb9c76a587b2394048ebd0f8) to `PYTHONPATH`.

In Python, patch Miles before parsing arguments and pass `--train-backend loom`.

```python
import loom_miles

loom_miles.patch_miles()
```

Replace `/data/rollout.pt` with 10 GPT-OSS samples saved via `--save-debug-rollout-data`. Replaying this batch for six SFT steps reached 34% BF16-relative MFU on two B300s.

```bash
python -m loom_miles.train \
    --hf-checkpoint openai/gpt-oss-20b \
    --actor-num-nodes 1 --actor-num-gpus-per-node 2 \
    --context-parallel-size 2 --expert-model-parallel-size 2 --dp-replicate-size 1 \
    --load-debug-rollout-data /data/rollout.pt --disable-rollout-global-dataset \
    --num-rollout 6 --rollout-batch-size 10 --global-batch-size 10 --micro-batch-size 10 \
    --loss-type sft_loss --log-probs-backend fused \
    --lora-rank 32 --target-modules attn,mlp,unembed --experts-shared-outer-loras \
    --lr 1e-4 --clip-grad 1.0
```

Policy losses with one optimizer step per rollout skip the actor's separate scoring pass, as Miles does for Megatron. Pass `--no-skip-actor-forward-only` to keep it and its `rollout/log_probs` metrics.

For synchronous multi-LoRA training, add `--multi-lora-n-adapters 2` alongside `--lora-rank`. Set `"metadata": {"adapter_slot": 0}` or `"metadata": {"adapter_slot": 1}` on each training prompt. The default single-turn text rollout selects `miles_lora` or `miles_lora_1` in SGLang and carries the same slot through packed training, including zigzag CP. Evaluation defaults to slot 0.

Slots share the rank, targets, loss normalization, learning rate schedule and published weight version. Loom clips gradients and maintains Adam state separately for each slot. Use the default weight transfer protocol. Custom generation and conversion hooks must set the request's `lora_path` and the training batch's `adapter_slots` consistently. See [the default hooks](loom_miles/rollout.py).

With `--use-dynamic-batch-size` and expert parallelism, use the largest `--max-tokens-per-gpu` that fits. Small microbatches can leave the GPUs waiting on kernel launches.

`--load` restores the run seed and microstep for stochastic rounding across world sizes and leaves PyTorch's global generators untouched. With `--no-load-rng` or older checkpoints missing the seed, Loom uses the configured `--seed`. Use `--no-load-optim` to skip Adam state while restoring weights, the learning rate schedule and rollout progress.
