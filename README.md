# Loom

Loom is a multi-LoRA training backend for [Spindle](https://github.com/modal-labs/spindle).

## Philosophy

- Use FSDP, EP and CP (AllGather-KV).
- Always LoRA-first. Run frozen base models at quantized precision.
- Use combined batches with masks, not padding.
- Be careful about numerics; use SR abundantly.
- Keep model architectures independent from each other.
- Focus on Blackwell performance (B200/GB200, B300/GB300).

## Run ShareGPT SFT

The trainer loads the pinned GPT-OSS-20B checkpoint and Harmony tokenizer by default. It caches the pinned ShareGPT file locally and streams fresh conversations for each update. AdamW trains rank-32 LoRA adapters on attention, experts and the output head by default. The loss covers assistant replies and their end markers.

```bash
LOOM_GPU=GB200:2 uv run modal run -m modal_train::main --num-gpus 2 \
    --model gpt-oss-20b --cp 2 --ep 2 --ep-backend peer --expert-compute mxfp4 \
    --context-length 8192 --steps 2
```

- `--batch-tokens` caps the optimizer update across all `num_gpus / cp` data ranks at 1,048,576 tokens by default. Loom stops before the next sampled document would exceed the cap after CP alignment. Unused capacity stays empty.
- `--microbatch-tokens` limits each packed microbatch on one data rank, including padding, before CP sharding. The general long-context target is 262,144 tokens. The default grows to fit a CP-aligned document and stays within the global batch.
- `--context-length` caps each independent document. GPT-OSS-20B defaults to 32,768 and supports up to 131,072. Several shorter documents can share a microbatch. Attention stays within document boundaries.
- `--head-chunk-size` defaults to 4,096 tokens for GPT-OSS-20B and CP. Each rank projects its own tokens over the full vocabulary. SFT immediately backpropagates each chunk's masked cross-entropy, then sends one assembled hidden-state gradient through the decoder. The GPT-OSS-20B trainer combines the frozen head and LoRA B in one BF16 matrix multiply with FP32 output. Backward writes scaled BF16 logit gradients for the projection GEMMs. Head backward work falls inside the reported forward phase.
- The GPT-OSS-20B trainer uses one policy for all 24 layers. With FP4 peer EP it saves combined BF16 gate/up values and recomputes SwiGLU up to 49,152 tokens per CP rank (98,304 total with CP2). This is the default for the example above. For a larger requested microbatch or longer document it checkpoints every decoder layer. Other GPT-OSS-20B training configurations default to whole-layer checkpoints.
- Choose either `--checkpoint-layers` for whole-layer replay or `--moe-save-preactivation bf16|mxfp8` for selective recomputation with FP4 peer EP. MXFP8 targets 65,536 tokens per CP rank. An explicit save format stays in effect even for larger microbatches. If memory runs short, reduce the cap while leaving room for the longest document.

Loom enables PyTorch expandable segments by default to accommodate varying pack sizes and expert loads. Explicit allocator settings take precedence.

The step runner requests deterministic PyTorch algorithms during forward, backward and optimizer updates. This also selects ordered FA4 backward reductions. The runner skips [PyTorch’s debug fill of uninitialized allocations](https://docs.pytorch.org/docs/main/utils/deterministic.html). Kernels must write every value they consume. The runner restores the caller’s deterministic mode and fill policy on exit. For bitwise replay, keep the hardware, software, parallelism, inputs and microbatch order fixed. Restore the optimizer, weights and RNG state, including the device counter for stochastic rounding.

The GPU trainer warms up on the first batch, restores the adapter weights and RNG state, and discards the temporary AdamW state. It then measures every requested update. Use step two for a warmed-up performance comparison. Each step reports elapsed time, token counts, peak allocated GPU memory, and padded and unpadded MFU against dense BF16 peak.

With `--cp 2 --ep 2` the same two ranks split the context and own 16 of the 32 experts in each layer. Each rank loads its own expert slice. The router stays replicated. `--ep-backend torch` uses NCCL all-to-all. On a local group of peer-addressable Blackwell GPUs, the trainer defaults to `--ep-backend peer`. A separate CUDA stream gathers expert inputs and LoRA features while the caller stream multiplies the previous wave. BF16 and MXFP8 use BF16 transfers. MXFP4 and NVFP4 transfer packed inputs and scatter down-projection outputs and input gradients directly to the token owners. CP communication and gradient reductions still use NCCL. With EP or FSDP, `--output-dir` saves a distributed training checkpoint including AdamW moments. With both degrees set to one it exports the LoRA adapter.

Use `--data` for a local ShareGPT JSON array and `--output-dir` to save the result. The Modal launcher retrieves these files and a Perfetto trace per rank in `traces/`. Use `--no-trace` to skip the extra replay. For a small CPU smoke test, run `uv run python -m loom.train --model tiny-dense --num-gpus 0 --batch-tokens 512 --context-length 512`.

## Extract log probabilities for custom losses

```python
from loom import logprobs_extract

# logits is CUDA float32 [T, D]. Each row requests K vocabulary IDs.
scores = logprobs_extract(logits, target_tokens)  # float32 [T, K]
centered = scores - scores.mean(dim=-1, keepdim=True)  # optional, for K > 1
```

Use int32 or int64 IDs on the same device, including `ids.view(-1, 1)` for a single target. Repeated IDs preserve their input order and accumulate gradients. A target of `-100` contributes zero value and gradient. Exclude those entries from any mean you compute. The operation accepts arbitrary upstream weights and supports first-order autograd.

Search for `_logprobs_extract` in [Perfetto](https://frontier.tail5292b.ts.net/traces/tr-793tRfIgV46A) to see the two forward kernels and the backward kernels. The selected-gradient kernel runs only when K > 1.

The [Triton extractor](loom/kernels/logprobs.py) reads each vocabulary tile once in forward. It combines partial normalizers with one maximum held out, so both `log1p(tail)` and the winning token's gradient retain the small probability mass of the other tokens. It saves the logits and three FP32 numbers per row, and never writes a full log-softmax matrix. Tiles cover 4,096 columns in forward and 2,048 in backward, independent of T. For multiple targets the backward kernel resolves duplicates with O(K²) work per row, intended for small candidate sets.

On [one B300](https://modal.com/apps/modal-labs/main/ap-XsnExrdzHG5t4i2W5xlcM7), median forward and backward times for FP32 logits of shape `[4096, 201088]` were 0.513 and 0.948 ms for K = 1 and 0.516 and 0.967 ms for K = 8. Counting one read in forward and one read and write in backward gives 6.38–6.95 TB/s across these cases. A device copy measured 6.86 TB/s. A [separate check](https://modal.com/apps/modal-labs/main/ap-9ajXiOwbiSi778j83ODDU4) found bitwise identical values and gradients for the same rows evaluated in smaller batches at K = 1, 8 and 32. This check covers the extractor given fixed logits.

The [combined head](loom/layers/head.py) packs the frozen weight and LoRA B once per active adapter per microbatch. With `Z = X @ A.T`, the projection multiplies `[X, Z] @ [W, B].T` directly into FP32. The same extractor kernels handle the SFT target. Backward computes the base input gradient and the gradient of Z in one multiply and skips the frozen weight gradient. The packed copy is temporary and checkpoint keys stay unchanged.

## Train multiple LoRA adapters in one batch

Each adapter can choose its rank and whether to train attention, feed-forward projections and the output head. All three targets default to enabled, following Thinking Machines’ recommended coverage. GPT-OSS uses shared-outer LoRA on the gate, up and down expert projections. Routers and base weights stay frozen. The tiny dense and DeepSeek presets also support their native MLP and attention projections, including the DeepSeek MLA input and output projections. [Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/)

```python
import torch
from loom import LoRAConfig
from loom.engine import Microbatch, train_step
from loom.models import build_model

model = build_model(
    "tiny-moe",
    lora_adapters=[LoRAConfig(rank=8), LoRAConfig(rank=16, train_unembed=False)],
)
optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
ids = torch.randint(model.vocab_size, (3, 128))
batch = Microbatch(ids, adapter_slots=torch.tensor([1, 0, 1]))
result = train_step(model, optimizer, [batch])
```

Slots range from zero to the number of adapters minus one. Pass one slot per document. Omitting slots selects slot zero.

Loom stably groups whole documents by adapter across the optimizer batch before forming token-capped microbatches. The token-file planner orders the selected source descriptors before distributing them across data-parallel replicas. For an already sharded input, each replica sorts its own documents before context sharding. A pack can contain multiple adapters, each occupying one contiguous span. An extra microbatch can be necessary to keep whole documents under the cap. Direct model calls with token-shaped slots require nondecreasing IDs in flattened token order. The trainer accepts token-shaped slots when it can achieve this order by moving whole documents and preserving causal token order.

For homogeneous adapters, `lora_rank` and `num_adapters` remain available. CP presets use the three-target configuration by default. Pass `lora_scope="tinker"` for the same coverage on one rank. The one-rank `lora_rank` shorthand preserves the original preset targets, including GPT-OSS `all` (attention and experts).

The trainer averages loss over all valid targets in the update. Each adapter has its own parameters and optimizer state. An adapter absent from the entire update keeps its weights and AdamW state. Use `save_adapter(model, path, adapter_slot=1, base_model_name_or_path=base_id)` to export slot 1, and `load_adapter(..., adapter_slot=0)` to restore it into slot 0 of a compatible model. Snapshot keys are independent of the slot.

A full multi-adapter AdamW training checkpoint also reserves zero-filled moment tensors for slots that have never trained. Allow for those tensors in checkpoint storage and host memory with ordinary replicated parameters. Restoring the checkpoint allocates live optimizer state only for previously trained parameters.

At the expert-layer boundary, pass `moe_fn(..., lora=factors, adapter_slots=slots)` with sorted slots, one per source token, and a leading adapter dimension on each of the six factors. The torch, CuTe and native FP4 peer paths support mixed slots. The native path groups LoRA work by expert and adapter while each frozen projection processes all its routed rows together.

## Gated expert kernels

Loom shares one routed MoE operator across standard SwiGLU, GPT-OSS clipped gates and Inkling softcaps. Frozen MXFP4 and NVFP4 expert banks support BF16 LoRA with FP32 adapter masters. Trainable MXFP8 expert banks use FP32 masters and 32×32 weight scales. Both support expert-parallel dispatch on Blackwell. [Routed MoE operator](loom/layers/moe.py)

GPT-OSS supports `--expert-compute bf16|mxfp8|mxfp4|nvfp4` with peer EP, expert biases and optional LoRA. For MXFP8, Loom prepares the frozen forward weights and input-gradient transposes once from the packed checkpoint. For MXFP8, MXFP4 and NVFP4, `--expert-grad-rounding stochastic` (the default) uses the model’s checkpointed device generator when casting activation gradients to MXFP8. Set `--expert-grad-rounding nearest` for nearest-even casts. The frozen expert weight transposes use nearest-even rounding in these trainer modes.

Native frozen NVFP4 banks keep the forward weights resident and generate a temporary MXFP8 transpose with stochastic rounding for each backward projection. Pass `adjoint_mode="cached"` to `NativeNVFP4Weight.prepare` to trade memory for reuse of the original nearest-even transpose. [Weight preparation](loom/kernels/blockscaled_moe.py)

Pass `group=ep_group, peer_plan=plan` to `loom.layers.moe_fn`. For BF16 and MXFP8 use [`prepare_peer_plan`](loom/kernels/nvlink_moe.py). For MXFP4 and NVFP4 use [`prepare_fp4_peer_moe`](loom/kernels/nvfp4_peer_moe.py), pass `plan.for_tokens(x.size(0))` for each call, and call `plan.close()` collectively after the final backward. Both plans use [32,768 routed rows per wave](loom/kernels/peer_pipeline.py) by default. This counts expert assignments on the receiving GPU after top-k routing. Inputs that fit in one wave stay on the caller stream. Set `gate_chunk_rows=None` when preparing the plan to disable pipelining for comparison.

With expert LoRA, `plan.save_preactivation = DType.BF16` saves the combined gate/up values after the adapter additions, the narrow adapter projections and routing metadata. This releases the expanded gate/up deltas and the SwiGLU output. Backward reconstructs SwiGLU for the down-A weight gradient, differentiates the gate and casts the base gradient to MXFP8 in one kernel. Backward replays the down projection locally on the expert owner, takes the dot product with the arriving unweighted gradient and returns one FP32 score gradient per route. This eliminates the per-route BF16 output snapshot. Set `plan.replay_down = False` to keep the snapshot for comparison. `--moe-save-preactivation mxfp8` stores one E8M0 scale per 32 E4M3 values. It cuts preactivation storage by 48.4% and changes backward numerics. For MXFP8 saves, replay uses the exact packed FP4 down input from forward. Re-quantizing the reconstructed activation would perturb the router gradient. BF16 saves regenerate the input from gate/up. The GPT-OSS trainer also recomputes normalized LoRA inputs from the residuals already held for RMSNorm backward. [Activation storage](loom/kernels/peer_activation.py) · [Fused backward](loom/kernels/gated_mxfp8_backward.py)

## Run a benchmark

The project uses Python 3.14 locally and on Modal, with Python 3.13 as the minimum. On Linux, `uv sync` installs the locked PyTorch 2.12.1 CUDA 13.2 stack used for the GB200 benchmarks. The GPT-OSS benchmark supports one GPU, replicated data parallelism, context-parallel attention and expert parallelism.

```bash
python -m pip install -e .
python -m loom.bench --model tiny-dense --device cpu --microbatches 2 --seq-len 128,64
```

The standard Modal benchmark replays variable-length ShareGPT sequences. The generator's `--batch-tokens` sets an upper bound of **1,048,576 (2²⁰) tokens** by default. Set the context cap once when generating the batch. For context parallelism, pass the same `--cp` degree to `loom.prepare_data` and the benchmark so the generator reserves alignment space for every document. Prepare the file locally and replay it on every GPU. Authenticate with `modal setup` if needed. The launcher uploads the token file and its provenance manifest, builds the image with the model provider, and writes the report to the local `--output` path.

```bash
python -m loom.prepare_data --context-length 32768 --output .bench-data/sharegpt-long.npz
LOOM_GPU=B300:2 modal run modal_bench.py --model gpt-oss-20b --weights pretrained \
    --token-file .bench-data/sharegpt-long.npz \
    --microbatch-size 1 --microbatch-tokens 131072 --lora-scope all --lora-rank 64 \
    --expert-weights mxfp4 --experts fused --checkpoint-layers \
    --head-backend fused --head-chunk-size 2048 --attention fa4 --fuse-dense \
    --warmup 1 --steps 2 --output result.json

LOOM_GPU=H200:2 modal run modal_bench.py --model tiny-moe --microbatches 2 \
    --seq-len 64,32 --lora-rank 0 --head-chunk-size 32 --output ddp.json
```

The default Modal request is one H200. Use `LOOM_GPU=B300` for Blackwell Ultra. For a workspace with access to the GB200 pool, `LOOM_GPU=GB200` selects the Grace ARM64 image. The H200 and Blackwell recipes pin PyTorch 2.12.1 with CUDA 13.2. Multi-GPU launches use one `torchrun` process per GPU. Set `--cp 2` for two GPUs to share a sequence. The released GPT-OSS-20B expert blocks and scales occupy 9.46 GiB with replicated experts or 4.73 GiB per GPU with EP2. Dense weights stay replicated with the default `--fsdp 1`. A run with BF16-resident experts needs about 39 GiB for all base weights. The benchmark defaults to rank-32 LoRA on presets. Use `--lora-rank 0` for full training. Custom factories default to full training and can declare their own adapter targets. [Modal GPU configuration](https://modal.com/docs/guide/gpu)

| Preset | Workload |
| --- | --- |
| `tiny-dense` | Two causal Transformer blocks with PyTorch scaled dot-product attention |
| `tiny-moe` | Same attention, four feed-forward experts, top-2 routing |
| `gpt-oss-tiny` | Small GPT-OSS with attention sinks and alternating full/sliding attention |
| `gpt-oss-20b` | Published 24-layer, 32-expert architecture. Pretrained LoRA runs keep the released expert weights packed in MXFP4 and support CP and EP |
| `deepseek-v3-tiny` | Two DeepSeek-V3 blocks exercising compressed Q/KV, grouped routing and a shared expert |

The benchmark defaults to seeded random weights. Use `--weights pretrained` to benchmark the released checkpoint. The default installation includes pretrained model loading and the Modal client. On Linux it also installs the CUDA 13 kernels for FlashAttention-4, QuACK and CuTe MoK. The loader streams the original packed expert tensors from safetensors. Attention, embeddings, the output head and expert biases use BF16. LoRA uses FP32 master parameters, gradients and AdamW moments. The standard B300 recipe uses BF16 for adapter matrix multiplies. [GPT-OSS configuration](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json)

On GPT-OSS, `--lora-scope all` adapts Q/K/V/O and the gate, up and down projections of every routed expert. Gate and up each share A across experts and learn a separate B per expert. Down learns a separate A per expert and shares B. The router, embeddings, output head and base weights stay frozen. Rank 64 trains 31,850,496 attention and 437,944,320 expert parameters. FP32 factors, gradients and both AdamW moments together take 7.00 GiB per replica. To reproduce the earlier 37.33% B300 result, set `--lora-scope qv --lora-rank 8` with one B300, 32K packing and decoder checkpointing off. [Tinker expert sharing](https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lora_param_count/) · [Thinking Machines layer ablation](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied)

| Expert configuration | Execution on CUDA |
| --- | --- |
| `--expert-compute mxfp4` | Uses the released FP4 codes and per-32 E8M0 scales for native A4W4 grouped GEMMs on Blackwell. The input gradient uses native MXFP8 GEMMs with a temporary weight transpose. |
| `--expert-compute nvfp4` | Requantizes each local projection once to NVFP4 with per-16 E4M3 scales and an outer scale per expert. Uses the same grouped MoE layer, BF16 LoRA and MXFP8 input gradients. The original MXFP4 checkpoint remains resident alongside the prepared NVFP4 weights. |
| `--expert-weights mxfp4 --experts fused` | Keeps the checkpoint blocks and scales resident. Temporarily decodes one projection to BF16 for a native grouped matrix multiply, then releases it. Fuses the gate bias and SwiGLU, and fuses output bias, route weighting and reduction. Backward decodes again for the input gradient. |
| `--expert-weights mxfp4 --experts fused-tiles` | Decodes tiles inside grouped Triton kernels for forward and input gradients. Uses BF16 matrix multiplies and avoids a full temporary expert projection. |
| `--expert-weights mxfp4 --experts eager` | Packed correctness reference with temporary BF16 projections and eager pointwise operations. |
| `--expert-weights bf16` | Keeps expanded BF16 experts resident. Select eager experts for the historical baseline, or `--experts grouped` for frozen native grouped GEMMs. Full-weight training defaults to the eager path. |
| `--experts cute` | Uses the shared routed MoE layer for GPT-OSS on SM100/SM103. Base GEMMs and LoRA factors compute in BF16. Supports full training and optional LoRA. Pretrained weights expand to resident BF16. Included in the Linux installation and the standard Modal image. |

`--attention fa4` uses native per-head sinks and full or causal sliding-window attention on independent rows. `--attention flex` selects the Transformers FlexAttention implementation. `--checkpoint-layers` recomputes each decoder block during backward to reduce retained activations. [Attention provider](loom/kernels/fa4.py)

`--fuse-dense` uses Inductor for RMSNorm. On Hopper and Blackwell, a CuTeDSL kernel rotates BF16 query and key heads of width 64 together. Other head shapes use the Transformers implementation. Use `--head-backend combined --head-chunk-size 4096` to benchmark the trainer’s FP32 logits with a bias-free BF16 LoRA head. `--head-backend quack` retains the separate projections and QuACK cross-entropy for comparison or a fully trainable head. For a frozen head, `--head-backend fused --head-chunk-size 2048` computes each target log probability and its gradient with respect to the hidden state while the logits are available. Backward multiplies that stored gradient by the upstream loss weight. This moves output-head gradient work into the forward phase and bounds the workspace by the chunk size. The frozen head and fused expert paths both preserve FP32 adapter training.

## Package layout and configuration

| Package | What belongs here |
| --- | --- |
| [`loom.models`](loom/models/) | One package per architecture, such as [GPT-OSS](loom/models/gpt_oss/) or [DeepSeek-V3](loom/models/deepseek_v3/). Model sizes share the same implementation. |
| [`loom.layers`](loom/layers/) | Reusable attention, linear projections, shared-outer expert LoRA and the routed MoE operator. The model supplies its activation, expert biases and checkpoint layout. |
| [`loom.kernels`](loom/kernels/) | Kernel launches and autograd wrappers for FA4, MXFP4 projections, expert dispatch and the output head. |

`Parallelism` takes four keyword-only arguments, each defaulting to one. For example, `Parallelism(num_gpus=4, cp=2, ep=2, fsdp=4)` describes three views of the same GPUs. The last axis varies fastest. The CLI takes the world size from torchrun.

| What is distributed | Layout | Derived degrees |
| --- | --- | --- |
| Documents | `[dp, cp]` | `dp = num_gpus // cp` independent microbatches |
| Dense parameters | `[dense_replicas, fsdp]` | `dense_replicas = num_gpus // fsdp` |
| Experts | `[expert_replicas, efsdp, ep]` | `efsdp = max(1, fsdp // ep)`, `expert_replicas = num_gpus // (ep * efsdp)` |

Each degree must divide the world size. When FSDP exceeds EP, EP must also divide FSDP. CP and EP can vary independently. On four GPUs with `--cp 2 --ep 2`, ranks 0 and 1 split one microbatch and ranks 2 and 3 split another. With `--fsdp 2`, those same pairs gather dense weights. With `--fsdp 4`, all four gather dense weights, and ranks 0 and 2 gather the first half of the experts while 1 and 3 gather the second half.

[Loom's FSDP2 setup](loom/fsdp.py) shards each decoder block and then the remaining parameters, including the embedding and vocabulary head. Sharded weights, gradients and AdamW moments use DTensor. Each block gathers its weights before use and releases them after forward. For LoRA, the trainer accumulates gradients locally through the last microbatch, then reduce-scatters to the shard owners and all-reduces across copies of each shard. Full training reduces after each backward to bound memory. Model construction still allocates the initial dense weights before sharding.

EP partitions whole experts. E-FSDP shards each owner's expert weights, biases and expert-specific LoRA factors across ranks with the same EP index. Each GPT-OSS expert projection registers one frozen [`BlockScaledTensor`](loom/block_scaled_tensor.py) parameter. Its logical shape is `[experts, out, in]` and its MXFP4 bytes keep the original `_blocks` and `_scales` checkpoint keys. FSDP gathers the physical components directly, even in groups with compressed LoRA communication. Row sharding uses the pinned PyTorch 2.12 FSDP copy-out internals to restore row order while keeping the DTensor placement. Native MXFP4 reuses the gathered values and caches repacked scales. Converting a GPT-OSS base to NVFP4 or MXFP8 also caches full converted weights for the local experts.

Shared expert factors in EP, trainable parameters of individually routed expert modules and multi-adapter trainables use a separate reduction that accounts for inactive parameters. This keeps AdamW from updating an unused adapter. These parameters and their optimizer state remain local to their expert owner or replicated across ranks.

```python
from loom import DType, Parallelism
from loom.models import build_model
from loom.parameter_policy import configure_parameter_numerics

layout = Parallelism(num_gpus=2, cp=2, fsdp=2)
assert Parallelism.from_dict(layout.to_dict()) == layout

rules = {
    "*.q_proj.lora_A.weight": {
        "forward_all_gather": "mxfp8",
        "gradient_reduce_scatter": "mxfp8",
    }
}
model = build_model("gpt-oss-tiny", dtype=DType.BF16, lora_rank=8,
                    numerics=rules, parallelism=layout)
policies = configure_parameter_numerics(model, parallelism=layout)
query_a = policies["model.layers.0.self_attn.q_proj.lora_A.weight"].to_dict()
```

For a distributed optimizer step, initialize the process group and call `layout.create_context_group()` on every rank. Call `layout.configure_experts(model)` before building the optimizer. Call `training_optimizer(model, device, lr, parallelism=layout)` to apply FSDP before creating AdamW. For a custom optimizer, call `layout.configure_fsdp(model)` first and put DTensors and ordinary tensors in separate groups for fused AdamW. Initialize the same logical weights on all ranks. With FSDP and EP both disabled, the helper uses DDP for replicas. Pass the runner, optimizer and context group to `train_step`. The engine aligns next-token labels before sharding. Built-in models use KV all-gather CP. For zigzag CP, the packer rounds each document’s physical length up to a multiple of twice the CP degree. Each rank takes an early chunk and its mirrored late chunk from every document, in document order. With full causal attention this gives every rank an equal number of physical query–key pairs. Minimum alignment adds at most 2 × CP − 1 positions per document. Padding carries zero supervised loss, and each document keeps its real length. CP1 requires no alignment padding. A shard can predict the next token on another rank. Packed offsets reset positions and suppress targets between documents. Each replica receives the full token and adapter metadata and stores activations only for its sequence shard between attention operations. All layouts normalize loss by the global count of supervised tokens.

Pass the same rules as a JSON file with `--numerics FILE` locally or on Modal. Keys are canonical parameter names or case-sensitive glob patterns. Each name may match one rule. A partial rule inherits the other fields, and setting `forward` alone requests the same operand dtype for backward. The benchmark report’s `numerics` object contains the resolved rules and can be saved as a new rules file for the same topology. Reapply the rules when constructing a model to resume a checkpoint. Expert adapter keys use the same logical paths as adapter snapshots.

FSDP defaults to the storage dtype for gathers and the gradient dtype for reductions. Before sharding, either collective can opt into [MXFP8 communication](loom/fsdp_collectives.py) for an FP32 or BF16 parameter. The example keeps FP32 LoRA masters and gradients. Each selected span sends one E4M3 byte per value and an E8M0 scale per 32 values. Blocks restart at shard and parameter boundaries. Other parameters in the same collective retain their original bytes.

- Weight shards use round-to-nearest-even before all-gather. Receivers decode into ordinary FSDP storage before the layer casts to its operand dtype.
- Gradient shards use stochastic rounding before all-to-all. The receiver decodes and sums in FP32 in source-rank order. Replica all-reduce stays in the original reduction dtype.
- The packing plan uses the pinned PyTorch version’s internal parameter order and padding. FSDP still allocates its normal staging buffers. All trainable parameters in a group with compressed gradient reduction must participate in each reduction.

| `ParameterNumerics` field | Meaning |
| --- | --- |
| `storage`, `master` | Resident weight format and FP32 optimizer master. An FP32 trainable parameter can be its own master. Frozen weights and legacy full-training leaves updated directly in BF16/FP16 have a null master. |
| `forward`, `backward` | Weight operand formats. Bias-free `loom.layers.Linear` projections and individual dense or expert LoRA factors support FP32, FP16 and BF16 operands. LoRA leaf gradients remain FP32. |
| `gradient` | Accumulated parameter gradient dtype, or null for frozen weights. |
| `forward_all_gather`, `backward_all_to_all` | Wire formats for gathering weights and exchanging activation adjoints. |
| `gradient_reduce_scatter`, `gradient_all_reduce` | Wire formats for the corresponding parameter-gradient reductions. DDP uses the leaf gradient dtype for all-reduce. |

A null communication field means the collective is absent. `DType` serializes to `fp32`, `fp16`, `bf16`, `mxfp8`, `mxfp4` or `nvfp4`. Block-scaled formats describe values plus scales. The packed GPT-OSS backend keeps the original MXFP4 bytes and supports native block-scaled or BF16 arithmetic. A model provider can declare fixed exceptions through `weight_operand_dtypes`, as DeepSeek-V3 does for its FP32 router. The config can describe future formats and layouts offline. An executable request for an unavailable kernel or collective raises an error. [Numerics schema](loom/numerics.py) · [Policy resolution](loom/parameter_policy.py) · [Parallelism](loom/parallelism.py)

## Trainer and models

The trainer takes an ordinary `nn.Module`, an optimizer and a function that maps a model and batch to an output tensor. The injected callback owns the objective. Miles supplies its existing scoring and loss closures, including step-wide normalization. The standalone benchmark supplies masked next-token cross-entropy. Both use the same four runner methods. [Loom engine](loom/engine.py) · [Miles StepRunner protocol](https://github.com/radixark/miles/blob/19e81bf7d4472433ca4d948941532af5de51f44b/miles/backends/training_utils/torch_native/step_runner.py)

```python
from loom.engine import StepRunner
from loom.miles import miles_forward

runner = StepRunner(model, optimizer, forward_fn=miles_forward)
scores = runner.forward_only_step(scoring_batches, compute)
runner.zero_grad()
logs = runner.forward_backward_step(training_batches, loss_closure)
metrics = runner.apply_step()  # Includes pre-update gradient L2 norm.
```

The Miles callback supports text at CP=1. Set `batch["adapter_slots"]` to one integer per document for a mixed-adapter step. The callback orders each supplied batch by document adapter for the model call and returns logits in the caller’s original order. For packed THD batches it first pads the independent documents into separate rows. This preserves document boundaries and position resets. Routing replay, native packed attention in this callback, chunk-aware Miles loss, actor registration and sampler publication are future integrations. [Batch adapter](loom/miles.py)

Architecture authors can use the shared PyTorch layers or supply an independent implementation. To benchmark an importable model, pass `--model mypkg.decoder:build`. The factory takes keyword arguments `device` and `dtype` and returns an `nn.Module` exposing `vocab_size`. Its normal forward takes integer IDs shaped `[B,S]` and produces logits shaped `[B,S,V]`. Optional `lora_targets` lists linear layer names. A custom factory can also accept `weights="pretrained"`. Set `LOOM_MODEL_PACKAGE=mypkg` to include the local package in the Modal image. The runner can use a model directly without the benchmark factory. [Factory](loom/models/factory.py) · [Optional model interface](loom/models/base.py) · [Shared layers](loom/layers/__init__.py) · [Native models](loom/models/tiny/model.py) · [HF reference provider](loom/models/transformers.py)

## Checkpoint names

Use the published architecture's Hugging Face parameter path for each logical base tensor. Preserve that path when adding LoRA or wrapping for DDP. For example, the GPT-OSS query projection uses the following keys.

| Tensor | Key | Shape |
| --- | --- | --- |
| Base weight, unwrapped PyTorch or canonical DCP model state | `model.layers.0.self_attn.q_proj.weight` | `[out, in]` |
| LoRA A, PEFT adapter file | `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` | `[rank, in]` |
| LoRA B, PEFT adapter file | `base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight` | `[out, rank]` |

The PEFT file prefix is `base_model.model.` followed by the complete architecture path. In memory and in the DCP model state, Loom attaches `lora_A.weight` and `lora_B.weight` directly to the projection. Ranks, adapter slot names, fused QKV slices and PEFT's runtime adapter name are absent from the portable keys. For packed GPT-OSS weights, the checkpoint stores the published `*_blocks` and `*_scales` names. The loader preserves those names and bytes. [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

- **Exchanging a linear-only adapter.** Call `loom.checkpoint.save_adapter(model, directory)` on one rank. A pretrained model supplies its base ID and revision. For custom weights, pass `base_model_name_or_path` and the corresponding revision. The directory contains `adapter_model.safetensors` and `adapter_config.json`. `load_adapter` validates the base identity, target names, rank, scaling and tensor shapes before applying weights. FP32 factors use unit scaling (`lora_alpha == r`). [Adapter I/O](loom/checkpoint.py)
- **Saving shared expert adapters.** For a GPT-OSS slot with expert adapters, `save_adapter` writes `loom_adapter_config.json` and `loom_adapter.safetensors` for loading in Loom. For example, `model.layers.0.mlp.experts.gate_proj.lora_A.weight` is a shared matrix shaped `[rank, hidden]`. The matching `lora_B.weight` is shaped `[experts, intermediate, rank]`. The manifest identifies each expert axis. Attention and output-head factors are included when enabled for that slot. Serving this layout requires loader support or conversion.
- **Resuming Loom.** Pass `{"train": TrainingState(model, optimizer, step)}` to PyTorch DCP save/load on all ranks. It stores the base and adapter tensors, optimizer moments and update count under canonical parameter names. Loom saves separate per-rank stochastic rounding cursors for model computation and FSDP communication when present. Restoring them requires the same world size. The caller tracks data position and other RNG state. Spindle's Miles-native resume directory requires its parametrization metadata and sharded adapter state. Megatron's `torch_dist` format likewise has its own sharded state dictionary and optimizer mappings. [Loom training state](loom/training_state.py) · [PyTorch DCP](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html) · [Megatron distributed checkpointing](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing) · [Spindle checkpoint reader](https://github.com/modal-labs/spindle/blob/798e4a2943476d11cb9198637977f2013a4af632/src/spindle/backends/miles_runtime/native_checkpoint.py#L14-L51)

For GPT-OSS Q/V, Spindle's sampler validator accepted a Loom adapter directory. Its pinned SGLang CPU loader read the prefixed PEFT keys and stacked Q, zero K and V slices exactly. This CPU check exercised file parsing and QKV packing with unused GPU runtime types stubbed. Live serving, expert adapters and other architectures still need end-to-end validation. Miles also has a sampler-specific export that omits the PEFT prefix. [Miles export mapping](https://github.com/modal-projects/miles/blob/e8142459617f8220825ddbacf054b8b17cabdd82/miles/backends/training_utils/checkpoint/adapter/key_mapping.py#L64-L74) · [SGLang QKV handling](https://github.com/modal-projects/sglang/blob/e003cf90c44c78249ce4ed3db3cf2f768af724a8/python/sglang/srt/lora/lora.py#L293-L336)

## Reading a benchmark

The canonical generator samples lengths approximately uniformly **by sequence count** from 512 through `--context-length` (default 32,768). It draws one integer per equal-width interval, shuffles the lengths using `--seed` (default 42), and stops when the next complete sequence and its CP alignment would exceed the token cap. To fill the requested lengths it tokenizes unsplit ShareGPT conversations with the pinned GPT-OSS chat template and a fixed date of 2025-08-05. Each row is a prefix of a different conversation. Every optimizer update replays that same batch. [Pinned ShareGPT source](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca/HTML_cleaned_raw_dataset) · [Pinned GPT-OSS tokenizer](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Generator](loom/prepare_data.py)

| Context cap | Conversations | Observed lengths | Real inputs | CP1 padding | CP2 padding | Next-token targets |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 240 | 514–8,165 | 1,041,815 | 0 | 373 | 1,041,575 |
| 32,768 | 62 | 557–32,444 | 1,047,068 | 0 | 96 | 1,047,006 |

The ragged NumPy archive stores int32 token IDs and int64 row offsets. Its JSON manifest records the corpus and tokenizer revisions, selected source rows, length policy and SHA-256. The runner reads the context cap and replays the generated batch by default. Each row predicts every real token after its first, including user text, assistant text and chat formatting. Loom masks pad targets and excludes padding from useful FLOPs and token throughput.

For a token file, `--global-batch-tokens` limits the number of real inputs. A ragged file contributes the longest prefix of whole documents that fits. Fixed-length `.npy` matrices of int32 IDs shaped `[sequences, seq_len]` contribute whole rows divided evenly across data ranks. Use the target model's tokenizer for custom rows. For synthetic inputs, set the shapes directly with `--seq-len`, `--microbatch-size` and `--microbatches`.

With FA4 or CP, a generated ragged file uses a 262,144-token microbatch target by default when `--microbatch-size 1` and `--pad-to-longest` is off. Loom packs consecutive whole conversations together. Positions restart at each chat, cumulative offsets isolate attention, and the loss mask excludes cross-chat targets. For example, `--microbatch-tokens 32768` packs the 62 conversations in the 32K fixture into 41 forward/backward calls on one GPU. The real-token, padding and useful-FLOP counts stay fixed.

SFT and packed token-file benchmarks [plan the full optimizer batch](loom/token_file.py) before assigning contiguous packs to data ranks. The packer uses the fewest packs that fit the token cap, preserve document order and give every data rank the same number of backward calls. It places boundaries near equal token intervals and leaves partially filled packs at their actual size. CP peers split each pack. Long individual documents can still cause differences in token counts and attention work.

Attention backend choice can affect expert selection in BF16. On a 513-token tiny GPT-OSS parity case on H200, FlexAttention changed three token/layer routing decisions relative to eager attention. The 99th percentile absolute change in next-token log probability was 0.00294. The largest change was 0.0828 with live routing and 0.00297 when the diagnostic replayed the eager expert indices.

Omitting `--token-file` uses seeded synthetic IDs for smoke tests and shape experiments. `--seq-len 256,128` uses two native-length microbatches. Adding `--pad-to-longest` keeps the examples and targets fixed while sending extra rows through attention and the experts. Both data modes divide the summed loss by the selected next-token count across the update and all replicas. `--routing` collects expert row counts per layer and rank in a separate pass after timing.

The JSON includes individual steps, mean forward/backward/optimizer times, total wall time, real and padded input counts, target tokens, throughput, and per-rank peak PyTorch allocated and reserved bytes. CUDA events measure phases. Wall time covers target normalization, clearing gradients, accumulation, gradient norm and the update. Model construction, input preparation, result gathering and routing diagnostics are outside that interval. Across ranks each step uses the slowest elapsed time for the reported phase. Throughput divides global real inputs or selected targets by wall time and GPU count. With `--head-chunk-size N`, the benchmark computes target log probabilities in chunks and replays the eager head projection in backward. CP presets default to 1,024 rows per chunk to bound vocabulary workspace. Explicit `--head-chunk-size 0` requests full logits. Full training in BF16 uses AdamW states in parameter dtype. LoRA uses FP32 parameters, gradients and AdamW states with GEMMs in activation dtype.

## Model FLOPs utilization

Each `loom.train` step prints `total_ms`, `mfu_unpadded_percent` and `mfu_padded_percent`. Both percentages use the slowest rank’s whole-step wall time and the sum of the participating GPUs’ dense BF16 peaks, including for native FP4 training. The unpadded estimate uses the original document lengths. The padded estimate uses each document’s executed width, including context-parallel alignment. Both count causal attention within each document and credit each independent data rank’s documents once. Prompt tokens count toward model work. `target_tokens` counts supervised positions separately. The step JSON includes both FLOP numerators and the aggregate peak in TFLOP/s. CPU runs and unrecognized GPU models emit `null` for the percentages.

The benchmark reports **whole-step MFU** and **forward-plus-backward MFU** as percentages. They share a numerator. The former uses mean wall time per optimizer update. The latter uses the mean slowest-rank forward-plus-backward time. Each independent data rank counts each real sequence once. The report divides the logical FLOP estimate evenly across its CP ranks and includes the BF16 peak of every physical GPU.

```text
useful FLOPs per update = sum over ranks of (forward + activation-gradient + weight-gradient FLOPs)
MFU (%) = 100 × useful FLOPs per update / (mean elapsed seconds × sum of per-GPU dense peak FLOP/s)
```

The `useful_matmul_v1` convention counts two FLOPs per multiply-add, top-k expert assignments, shared experts, router projections and causally visible QK/PV pairs (including sliding windows). Each block processes S real input rows per sequence. The head receives credit for S−1 next-token predictions. LoRA includes adapter gradients and the frozen base projections needed to propagate them. Padding, rematerialization and optimizer arithmetic get no numerator credit. Their elapsed time stays in the corresponding denominator. Elementwise operations and embeddings are outside the estimate. This is an architecture-specific estimate of useful model work; CUPTI traces measure executed kernels. [FLOP formulas](loom/flops.py) · [Independent matmul-counter checks](loom/mfu_oracle_test.py) · [PaLM, Appendix B](https://arxiv.org/abs/2204.02311)

The JSON records integer counts, the aggregate peak and achieved TFLOP/s. Each rank records its peak source and derivation. All MFUs use a dense BF16-equivalent denominator, including runs with MXFP4 expert weights. Nominal dense BF16 peaks per GPU are 312 TFLOP/s for A100 (40/80 GB PCIe or SXM4), 362.05 for L40S, 989.5 for H200 SXM, 2,250 for B200 and B300 SXM, and 2,500 for GB200 and GB300. A run uses its reported hardware name. Unknown GPU types produce a null MFU unless you supply the dense BF16 peak via `--peak-tflops`. CPU reports use null MFU percentages. Custom providers can implement `estimate_flops(sequence_lengths) -> FlopCount`. The denominator uses nominal peak even if clocks are power-limited. [Peak resolver](loom/hardware.py) · [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) · [HGX B300](https://www.nvidia.com/en-us/data-center/hgx/) · [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)

## Perfetto traces

`loom.train` replays the last microbatches after timing with a temporary optimizer and restores the adapter and RNG state. It writes `traces/rank-0000.json.gz` and one file per additional rank by default. Change the directory with `--trace-dir` or opt out with `--no-trace`. The benchmark captures an additional update when you pass `--trace-dir`. The launcher returns one compressed Chrome trace per rank to that local directory. Open `rank-0000.json.gz` with **Open trace file** in [Perfetto](https://ui.perfetto.dev/).

```bash
LOOM_GPU=H200 modal run modal_bench.py --model gpt-oss-20b --weights pretrained \
    --microbatches 2 --seq-len 256,128 --trace-dir traces/gpt-oss --trace-activities cuda

LOOM_GPU=B300 modal run modal_bench.py --model tiny-moe \
    --trace-dir traces/tiny-moe --trace-activities cpu,cuda --trace-stacks
```

On a GPU the default is CPU and CUDA. CUDA-only traces show the kernel timeline and runtime correlations. The default operator trace labels `loom.layer.{n}.forward`, `loom.layer.{n}.backward`, `loom.head.forward` and `loom.head.backward`. It keeps PyTorch’s native optimizer step label. Search for `Optimizer.step#AdamW.step` or `aten::_fused_adamw_` at the end of the update. Layer backward includes any recomputation. Only the GPU stream with the most cumulative kernel time shows these labels. Every stream retains its kernels. Use `--trace-labels all` for detailed phase, recompute, LoRA and kernel annotations on all streams. `--trace-stacks` adds host call sites to CPU events, which can be followed to their CUDA kernels. Use `--trace-activities cpu` for CPU-only traces. The local `python -m loom.bench` command accepts the same flags.

For a long training step use `--trace-mode phases` to record CPU and CUDA stream intervals for every microbatch and the optimizer. The spans contain sequence lengths and real and padded counts. For individual operator and kernel details use the default `--trace-mode operators`. With `--trace-labels all` and CPU and CUDA enabled, search for `loom.lora.` to locate the attention factors and expert adapter operations on the timeline. A focused replay with `--microbatches 1 --microbatch-size 1` uses the first row of the same corpus.

## ShareGPT benchmarks on Modal

Reports and Perfetto traces are generated locally. Pass an output path under the Git-ignored `benchmarks/` directory to retain a run.

### GPT-OSS-20B on two B300s with CP2 and EP2

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main --num-gpus 2 \
    --model gpt-oss-20b --cp 2 --ep 2 --ep-backend peer --expert-compute mxfp4 \
    --context-length 8192 --steps 2 --microbatch-tokens 262144 \
    --moe-save-preactivation mxfp8
```

B300s exchange CUDA allocation file descriptors over local Unix sockets when the host lacks CUDA fabric handles. GB200s use fabric handles. Both map peer buffers into the same layout and use the same kernels.

These runs use rank-32 LoRA, 32,768 expert rows per wave and 4,096-token head chunks. Step two included 1,043,184 ShareGPT tokens, padded to 1,048,576, and 780,726 supervised targets. Timing includes AdamW and excludes compilation, warmup and the separate trace replay. MFU uses 4.5 PFLOP/s aggregate dense BF16 peak. Peak allocation is the larger rank's PyTorch measurement and excludes external peer mappings.

| Configuration | Microbatch cap | Microbatches | Step | Unpadded MFU | Padded MFU | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Whole layers](https://modal.com/apps/modal-labs/main/ap-TJAcvlBaUPl8zFAVp2yG0k) | 262,144 | 4 | 14.54 s | 26.25% | 26.40% | 63.5 |
| [BF16 gate/up](https://modal.com/apps/modal-labs/main/ap-BA93k8WvCUD6vrBeNuxU5Q) | 196,608 | 6 | 11.44 s | 33.37% | 33.54% | 201.1 |
| [MXFP8 gate/up, Inductor RoPE](https://modal.com/apps/modal-labs/main/ap-oNGXnuNLUvHwevDBhZWVWe) | 262,144 | 4 | 11.14 s | 34.27% | 34.46% | 215.1 |
| [MXFP8 gate/up, CuTeDSL RoPE](https://modal.com/apps/modal-labs/main/ap-vZ2FH2WFAxoW0q9aK13rXo) | 262,144 | 4 | 10.27 s | 37.16% | 37.37% | 215.1 |
| [CuTeDSL RoPE and tuned MXFP4 cast](https://modal.com/apps/modal-labs/main/ap-PbL6bIaP5rfFBkEJZddS7M) | 262,144 | 4 | 10.10 s | 37.78% | 37.99% | 215.1 |
| [Tuned SwiGLU, ordered reductions and debug fills](https://modal.com/apps/modal-labs/main/ap-ntFMw1hviGnMTI2SRFj9Kk) | 262,144 | 4 | 12.01 s | 31.77% | 31.95% | 215.1 |
| [Tuned SwiGLU, ordered reductions without debug fills](https://modal.com/apps/modal-labs/main/ap-Xk2rJLzww5MtM8A5czZ7Bp) | 262,144 | 4 | 11.30 s | 33.77% | 33.96% | 215.1 |

The 262,144-token BF16 save ran out of memory on rank 1. Reducing the cap to 196,608 kept the BF16 saves. The last four runs use MXFP8 saves and CuTeDSL RoPE. Only the last two runs request deterministic PyTorch algorithms, including ordered FA4 backward reductions. The earlier 10.10 s timing used unordered FA4 backward.

The last run also replayed the final batch twice from identical post-step weights, optimizer and RNG state. The slower rank took 12.04 s with debug fills and 10.75 s without them. Both runs kept ordered FA4. The loss, gradient norm and bytes of all 338 trainable tensors, 338 gradients and 1,014 AdamW state tensors per GPU matched. This checks a single update. The [GPU 0 trace](https://frontier.tail5292b.ts.net/traces/tr-fdm8kJC6VMAq) and [GPU 1 trace](https://frontier.tail5292b.ts.net/traces/tr-jj6rObfA5WIK) show a separate replay without debug fills. Search for `_lora_swiglu_save_preact` and `_cast_mxfp4` to inspect the expert activation and cast.

Two additional runs used the combined FP32 head, MXFP8 activation saves and deterministic algorithms with debug fills disabled. Step two took [11.12 s](https://modal.com/apps/modal-labs/main/ap-VmJoJlOJgF9fFPGCqmJKT6) and [10.76 s](https://modal.com/apps/modal-labs/main/ap-oxZPrPoQXs9SmIGAJ90REH), or 34.33–35.45% unpadded and 34.52–35.65% padded BF16-equivalent MFU. Both runs reported loss 0.682438 and a peak of 215.1 GiB per GPU. The two timings illustrate run-to-run variation.

With [eight query heads packed per KV head in FA4 backward](https://modal.com/apps/modal-labs/main/ap-54oLdO3PsWNZQTHiIPpKe4), step two took **9.79 s** at **38.98% unpadded and 39.20% padded MFU**. Peak allocation stayed at 215.1 GiB per GPU. The main backward kernels across 96 attention calls took 947 ms on [GPU 0](https://frontier.tail5292b.ts.net/traces/tr-8kfnm5rrJz93) and 900 ms on [GPU 1](https://frontier.tail5292b.ts.net/traces/tr-f9zOUcF64jh-) in the separate trace replay.

A [paired replay](https://modal.com/apps/modal-labs/main/ap-s8KGoiL5xfcqzkUeaYCj85) restored the same weights, AdamW moments and RNG state before each second update. Standard FA4 took 11.11 s and packed FA4 took 9.54 s (40.02% unpadded, 40.25% padded). Both produced the same loss of 0.682147. Relative L2 differences across the trainable tensors on each rank reached 0.0854% for gradients and 1.01% for AdamW updates. Repeating packed FA4 reproduced all 338 gradients, 338 updates and 1,014 AdamW state tensors per rank bit-for-bit. This checks one update only.

With packed FA4 and the default QuACK scheduler, [two replays per variant](https://modal.com/apps/modal-labs/main/ap-QPXFUKDKmEmLKQGi9GA9tL) measured the effect of contiguous local stores during down replay and warp-cooperative destination loads for peer writes. Mean step time fell from 9.42 s to **9.17 s** (41.61% unpadded, 41.84% padded MFU). All gradients, updates and AdamW state tensors matched bit-for-bit on both ranks for this batch. [GPU 0 trace](https://frontier.tail5292b.ts.net/traces/tr-VxryBFmFo417) · [GPU 1 trace](https://frontier.tail5292b.ts.net/traces/tr-ueEB00XcsAbp)

A [layer check](https://modal.com/apps/modal-labs/main/ap-lkD8fgquUtf5e9blm3zQht) used checkpoint weights and synthetic hidden states with fixed stochastic rounding draws. Within each save format, down replay matched stored outputs bit-for-bit for the input, score and six LoRA gradients. Changing gate/up storage from BF16 to MXFP8 still changes SwiGLU backward. This test does not establish convergence.

A [24-layer numerical check](https://modal.com/apps/modal-labs/main/ap-KgRpgWIfGvQRPhfaC8qOSh) on 16,384 ShareGPT tokens also tried the [SonicMoE reordering](https://github.com/Dao-AILab/sonic-moe/blob/main/assets/2026-04-22-sonicmoe-blackwell.md). Moving the score derivative through the down projection lets backward reuse its input gradient. With Loom's MXFP4 forward operand, the relative L2 error against stored-output score gradients was 2.91% using the MXFP8 adjoint and 0.48% with BF16. Loom retains packed down replay for MXFP8 saves.

#### Kernel timings

For packed grouped-query attention, [Loom](loom/kernels/fa4.py) keeps frozen sinks in forward. The saved output and log-sum-exp include their contribution. Only trainable sinks need a sink gradient. Loom derives the group size from the query and KV head counts. For deterministic backward, Loom requests full groups when there are at most 16 query heads per KV head and at least one sequence–KV head pair per GPU multiprocessor. This avoids a separate reduction across thread blocks. FA4 chooses the packing for other workloads and unsupported layouts. Forcing a group of 128 failed a B300 repeatability check. [B300 shape sweep](https://modal.com/apps/modal-labs/main/ap-J9kYdAEHpFHYbYmB7JXrnC) · [H200 checks](https://modal.com/apps/modal-labs/main/ap-tmJgy5uAIRqgAMRaoMrQLG)

Different grouping changes summation order. In an [isolated comparison](https://modal.com/apps/modal-labs/main/ap-UmTWNGJc3D80HNJQsrmag2) using synthetic inputs for all four GPT-OSS step-two layouts on each rank, outputs and query gradients matched exactly. Key and value gradients differed by at most 0.028% in relative L2.

At 131,072 tokens per GPU, the original transposed RoPE tables separated adjacent frequencies by 256 KiB. Loom makes the tables contiguous once per microbatch. [Inductor and Triton measurements](https://modal.com/apps/modal-labs/main/ap-py8YsYfVlLSfNVAJMVjTLa) took 10.47 ms for original RoPE, 6.44 ms for Inductor with contiguous tables and 0.782 ms for tuned Triton per layer, including both directions. [CuTeDSL](https://modal.com/apps/modal-labs/main/ap-LyWd9l8IvyBmpbOlNmZ9YD) took 0.713 ms and matched the BF16 reference outputs and gradients bit-for-bit. On GPU 0 RoPE fell from 1,049 ms to [67 ms per trace](https://frontier.tail5292b.ts.net/traces/tr-p5dLGJ83T2Lo).

The [B300 activation benchmark](https://modal.com/apps/modal-labs/main/ap-OXGv64SCJZXSo80WCtkxR6) used 2,880 columns. Times are medians of 21 warmed CUDA-event samples. Effective bandwidth counts useful tensor reads and writes and excludes padding, metadata and allocator work.

| Forward kernel | Rows | Original | Tuned Triton | CuTeDSL trial | Tuned TB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `_cast_mxfp4` for source tokens | 131,072 | 361 µs | 144 µs | 141 µs | 6.62 |
| `_cast_mxfp4` for routed down inputs | 524,288 | 1,663 µs | 552 µs | 541 µs | 6.93 |
| `_lora_swiglu_save_preact` with MXFP8 saves | 524,288 | 3,017 µs | 2,584 µs | — | 7.05 |

The MXFP4 cast reads 2 bytes and writes 0.5 bytes of codes plus 1/32 byte of scale per value. The Triton implementation handles both layouts with a single BF16 magnitude reduction and exact power-of-two scaling. Its codes and scales matched the previous implementation, including blocks filled with each BF16 bit pattern. The small CuTeDSL speedup would save about 1.4 ms over 96 calls of each layout per update.

`_lora_swiglu_save_preact` adds both LoRA deltas, saves the gate/up pair for backward and writes BF16 SwiGLU for the down adapter. MXFP8 saves bring the total to 12.0625 bytes per output. In a [fusion trial](https://modal.com/apps/modal-labs/main/ap-2I6QTVLsrnvh29EFplsJaJ), the fastest joint SwiGLU and MXFP4 cast took 3.63 ms. The two tuned kernels total 3.14 ms, so Loom launches them separately.

#### Saved memory per decoder layer

A [three-layer probe](https://modal.com/apps/modal-labs/main/ap-pmBgiX9fJAKBUypLU7jkta) used the first 262,144-token pack from this workload. Each GPU owned 131,072 tokens and processed about 524,288 expert assignments per layer. The table averages the two ranks and one full and one sliding layer after the first layer. It counts live storage saved for backward once, excluding model parameters, optimizer state and temporary buffers.

| Saved tensors with MXFP8 gate/up | GiB per GPU per layer |
| --- | ---: |
| Combined gate/up including 0.088 GiB of block scales | 2.900 |
| Packed FP4 input and scales for down replay | 0.748 |
| Two RMSNorm inputs | 1.406 |
| Attention queries and output, 1 GiB each | 2.000 |
| Attention K/V including CP context, 0.625 full or 0.273 sliding | 0.449 |
| FA4 log-sum-exp | 0.031 |
| Rank-32 projections, 0.094 for MoE and 0.031 for attention | 0.125 |
| Routing, normalization statistics, adapter casts and other metadata | 0.041 |
| **Estimated recurring total** | **7.70** |

The [earlier probe](https://modal.com/apps/modal-labs/main/ap-PPyfOi1di3gBgXClUY67mY) measured about 11.17 GiB per layer. Replay removes the 2.813 GiB of expert outputs and 1.406 GiB of normalized LoRA inputs, then adds the packed down input. Across 24 layers the new estimate is 185 GiB per GPU. The FA4 output doubles as the output adapter input. The first frozen embedding keeps its normalized input since it has no saved RMSNorm input to reuse.

### Earlier GPT-OSS-20B results on two B300s with FSDP2 and EP2

```bash
LOOM_GPU=B300:2 uv run modal run -m modal_train::main --num-gpus 2 \
    --model gpt-oss-20b --fsdp 2 --ep 2 --ep-backend peer --expert-compute mxfp4 \
    --context-length 8192 --steps 2 --microbatch-tokens 131072 \
    --moe-save-preactivation mxfp8
```

The [paired run](https://modal.com/apps/modal-labs/main/ap-c6YjPkQPVD2gYEXjv5paLo) compared the configuration above with `--fsdp 1` on the same GPUs. Both used the earlier fixed-size padding policy, CP1 and five microbatches per rank. The comparison added an extra warmup on the exact second batch to exclude compilation for new sequence shapes. Each row reports a single measurement of step two including AdamW.

| Layout | Step | Unpadded BF16 MFU | Padded BF16 MFU | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: |
| DP2 + EP2 | 9.701 s | 39.34% | 39.58% | 208.18 |
| FSDP2 + EP2 | 9.727 s | 39.23% | 39.48% | 208.66 |

Both runs produced loss 0.68251041338. After reconstructing the sharded tensors, all 338 trainable weights per rank, their gradients and both AdamW moments matched exactly. The reported gradient norms differed by 3.3 × 10⁻⁸. The [GPU 0](https://frontier.tail5292b.ts.net/traces/tr-D_9leHGsjTKW) and [GPU 1](https://frontier.tail5292b.ts.net/traces/tr-c7xa2jazdLx9) traces show 25 reduce-scatter calls for the update, one per decoder block and one for the root.

### GPT-OSS-20B on four B300s with CP2 and EP2

The [same-node comparison](https://modal.com/apps/modal-labs/main/ap-ULzn5mmmoxZ7N05NiYM4MN) used rank-32 LoRA, FP32 adapter communication, MXFP4 peer experts, MXFP8 saved gate/up activations, an 8,192-token context cap and a 262,144-token microbatch cap before CP. Each row reports the median of three timed replays of step two, including AdamW, after warming up that batch. The aggregate dense BF16 peak was 9 PFLOP/s.

| Dense shards | Expert shards per EP owner | Step | Unpadded BF16 MFU | Padded BF16 MFU | Peak GiB/GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 4.561 s | 41.84% | 41.86% | 216.24 |
| 4 | 2 | 4.596 s | 41.52% | 41.54% | 212.10 |

The 240 ShareGPT documents contained 1,043,184 real tokens and 780,726 supervised targets. CP2 added 372 alignment tokens. The two data ranks received packs of 261,132 and 261,264 tokens versus 260,892 and 260,268. The [earlier run](https://modal.com/apps/modal-labs/main/ap-JUFk8ZpXxNLJNLL8q6CyWq) divided the documents by count before packing and filled the global batch to 1,048,576. It needed three synchronized calls per rank and took 6.597 seconds with four dense shards.

A [repeat with BlockScaledTensor](https://modal.com/apps/modal-labs/main/ap-OGpHc3kmUgXqFG0W59hYZE) took 4.595 seconds with four dense shards and reached 41.53% unpadded BF16 MFU. The loss and gradient norm matched the four-shard comparison exactly. Each GPU held 113.07 MiB of expert projection storage per layer including repacked scales. [Rank 0 Perfetto trace](https://frontier.tail5292b.ts.net/traces/tr-2TFThSR11V9_)

A [separate four-shard run](https://modal.com/apps/modal-labs/main/ap-88SHEkzG365JqB32Xk8CJl) used MXFP8 for gathers and gradient reductions of sharded LoRA factors. The median was 4.752 seconds, 40.15% unpadded and 40.17% padded BF16 MFU. The [trace](https://frontier.tail5292b.ts.net/traces/tr-u3zUIVF-gIAE) shows 49 NCCL send/receive kernels in place of the 49 FP32 reduce-scatters. This changes training numerics. Step-two loss was 0.679036 with MXFP8 communication and 0.682850 with FP32.

### Earlier GPT-OSS-20B results on two GB200s with CP2 and EP2

The ShareGPT command above uses MXFP4 peer EP, rank-32 LoRA on attention, experts and the head, stochastic MXFP8 activation gradients, and alternating 4,096-token head chunks. These are individual second updates after an untimed warmup. Each includes AdamW and excludes the extra trace replay. The 8,192-token context cap yielded 1,043,184 real input tokens, 1,048,576 with padding and 780,726 supervised targets. MFU uses 5 PFLOP/s aggregate dense BF16 peak. Peak memory is the larger rank's PyTorch allocation and excludes external NVLink mappings.

| Microbatch cap | Saved gate/up | Decoder layers replayed | Step | Unpadded MFU | Padded MFU | Peak GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 65,536 | Separate base and deltas | 0 | 11.29 s | 30.42% | 30.58% | 151.6 |
| 98,304 | Combined BF16 | 0 | 10.81 s | 31.76% | 31.92% | 142.7 |
| 131,072 | Combined MXFP8 | 0 | 10.74 s | 31.98% | 32.16% | 153.4 |
| 262,144 | Whole layer checkpoint | 24 | 14.05 s | 24.44% | 24.58% | 63.5 |

The 98,304-token BF16 run keeps attention and routing state for backward. Its full-step Perfetto traces show layer and head labels on the main GPU stream. [Rank 0](https://frontier.tail5292b.ts.net/traces/tr-DfhFyBcn8MFG) · [Rank 1](https://frontier.tail5292b.ts.net/traces/tr-xZPInF50ujzp)

In a separate 16,384-token replay comparison with nonzero adapters, loss and routing matched across both storage formats. The largest per-rank gradient relative L2 differences from the original run were 1.47% for a repeat, 1.54% for BF16 saves and 3.98% for MXFP8 saves. This checks one update. Long-run convergence with compressed saves is unverified.

### Two-GPU context-parallel training

The earlier pretrained GPT-OSS-20B measurement used Ulysses on two B300s in one CP group, with two shared-outer expert adapters at ranks 64 and 32. Both adapters cover Q/K/V/O, expert gate/up/down, and the output head. The optimizer updated 724,273,152 FP32 parameters. Frozen expert weights stayed resident in MXFP4 and the fused expert backend decoded them to BF16 for GEMMs. Full and sliding-window attention used FA4.

```bash
LOOM_GPU=B300:2 modal run modal_bench.py --model gpt-oss-20b --weights pretrained \
    --token-file .bench-data/sharegpt-long.npz --cp 2 --microbatch-tokens 131072 \
    --microbatch-size 1 --lora-adapters '[{"rank":64},{"rank":32}]' \
    --expert-weights mxfp4 --experts fused --checkpoint-layers --fuse-dense \
    --head-chunk-size 1024 --attention fa4 --warmup 1 --steps 2 \
    --output benchmarks/cp-attention/full-gpt-oss-20b.json
```

Each update consumed 62 ShareGPT documents, 1,047,068 real tokens and 1,047,006 next-token targets in 1,048,576 tokens including padding. CP ranks shared each pack. The table reports the mean of two updates after one warmup and the highest peak allocation across the two GPUs. MFU uses 22.511 PFLOPs per update divided by elapsed time and 4.50 dense BF16 PFLOP/s across both GPUs.

| Global pack cap | Decoder checkpointing | Microbatches | Forward s | Backward s | Step s | Real tokens/s | Whole-step MFU | Peak GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | Off | 19 | 9.07 | 12.91 | 21.96 | 47,677 | 22.78% | 206.49 |
| 65,536 | On | 19 | 9.06 | 20.82 | 29.89 | 35,036 | 16.74% | 43.60 |
| 131,072 | On | 9 | 9.49 | 21.53 | 31.04 | 33,734 | 16.12% | 61.31 |

At a cap of 131,072 without decoder checkpointing, rank 1 ran out of memory in expert SwiGLU with 252.75 GiB allocated. For the fastest measured configuration above, change the command to `--microbatch-tokens 65536` and omit `--checkpoint-layers`.

The end-to-end GPT-OSS-20B operator traces capture a forward pass, backward pass and AdamW update with the first two ShareGPT documents packed together (32,444 and 14,757 tokens). Both ranks ran all 24 layers with FA4 and no decoder checkpointing. Rank 0 executed 7,272 CUDA kernels and rank 1 executed 10,902. [Rank 0 Perfetto](https://frontier.tail5292b.ts.net/traces/tr-7_X9a8CyYno_) · [Rank 1 Perfetto](https://frontier.tail5292b.ts.net/traces/tr-PtlToAWN6ZMy)

A separate two-B300 test compared a complete GPT-OSS-tiny update against single-GPU BF16 FA4. The same packed inputs gave loss 6.25000270 over 317 supervised targets. Relative L2 error was 0.155% for the concatenated adapter gradients and 0.124% for the AdamW update. The mixed-adapter operator traces below use four synthetic 257-token sequences and include CPU and CUDA events. [Parity test](loom/context_parallel_trainer_test.py) · [Rank 0 Perfetto trace](https://frontier.tail5292b.ts.net/traces/tr-kNWSiSEgY3UJ) · [Rank 1 Perfetto trace](https://frontier.tail5292b.ts.net/traces/tr-UosqsjxlzqRR)

### Full training at exactly 131,072 tokens per sequence

Eight non-overlapping, alternating book windows (Project Gutenberg 2600 and 1184) provided 1,048,576 real GPT-OSS tokens and 1,048,568 targets. Each pack contained one window and selected one of the two adapters. The trainer configuration matched the two-B300 CP run above, including the frozen MXFP4 expert weights, ranks 64/32 and 1,024-row chunked vocabulary head. The warmup and two measured updates used the same windows. Useful FLOPs were 56.297 PFLOPs per update.

| GPT-OSS decoder layers recomputed | Forward s | Backward s | AdamW ms | Step s | Whole-step BF16 MFU | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 24 (`--checkpoint-layers`) | 12.75 | 36.59 | 13.64 | 49.35 | 25.35% | 53.65 |
| None | 12.29 | 24.50 | 13.95 | **36.81** | **33.99%** | 248.77 |

The fastest configuration processed 28,489 real tokens/s across both GPUs. A separate profiled update captures all eight forward and backward passes plus AdamW. [Rank 0 full-step Perfetto](https://frontier.tail5292b.ts.net/traces/tr-EefmmoQCBRtL) · [Rank 1 full-step Perfetto](https://frontier.tail5292b.ts.net/traces/tr-riN5iommu2-x)

### Single-GPU replicated baselines

Each run below used one GPU and the same 32K-cap ShareGPT file. The released BF16 GPT-OSS-20B base was frozen. AdamW updated 1,990,656 FP32 rank-8 Q/V LoRA parameters. Each run used FlexAttention, decoder block checkpointing, a 256-row checkpointed output head, one full warmup, and two timed updates.

| GPU | Forward s | Backward s | Optimizer ms | Step s | Real inputs/s | Whole-step MFU | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 | 61.9 | 122.0 | 4.7 | 183.9 | 5,693 | 12.05% | 51.4 |
| B300 | 60.0 | 117.0 | 5.4 | 177.0 | 5,915 | 5.51% | 51.4 |
| GB200 | 77.3 | 165.9 | 4.2 | 243.3 | 4,304 | 3.61% | 51.4 |

At the 8,192 context cap, B300 took 287.0 s per update over 240 microbatches, achieving 3,630 real inputs/s and 2.60% whole-step MFU with 42.2 GiB peak allocated. That sample has a different length distribution and useful FLOP count.

The detailed B300 Perfetto capture follows the 32,444-token conversation in isolation. Its 77,918 GPU kernels include 48 FlexAttention forwards and 24 backwards. Decoder checkpointing replays the 24 forwards during backward. Together these attention kernels account for 50.2% of summed GPU activity duration on that row.

On the same row, 12 full-attention backward kernels accounted for 1,017 ms and 12 sliding-window backward kernels accounted for 59 ms. The MXFP4-resident, FA4 and fused-expert run used 6,722 GPU kernels. The isolated, unprofiled optimizer update took 1.218 s for that row, versus 4.725 s in the original configuration.

### B300 whole-step optimization

Every row below uses rank-8 Q/V LoRA and replays the same 62 conversations, 1,048,576 tokens including padding and 21.932 PFLOPs of useful model work per optimizer update. Each timing is the mean of two complete updates after one warmup. At the B300 dense BF16 peak of 2.25 PFLOP/s, 30% MFU requires a step time of 32.492 s or less.

| Expert weights and execution | Attention | Decoder checkpointing | Head | Step s | BF16-equivalent MFU |
| --- | --- | --- | --- | ---: | ---: |
| BF16, per-expert loop | Flex | On | Checkpointed chunks | 177.02 | 5.51% |
| BF16, per-expert loop | Flex | Off | Checkpointed chunks | 129.84 | 7.51% |
| MXFP4, grouped reference | Flex | Off | Checkpointed chunks | 96.69 | 10.08% |
| MXFP4, grouped reference | FA4 | Off | Checkpointed chunks | 50.04 | 19.48% |
| MXFP4, fused experts | FA4 | Off | Checkpointed chunks | 37.25 | 26.17% |
| MXFP4, fused experts | FA4 | Off | Fused frozen head | 33.57 | 29.03% |
| MXFP4, fused experts, RMSNorm and RoPE | FA4 | Off | Fused frozen head | 27.72 | 35.16% |
| Same configuration, 32K microbatch packing | Varlen FA4 | Off | Fused frozen head | 26.11 | 37.33% |
| Same configuration, 64K microbatch packing | Varlen FA4 | Off | Fused frozen head | 25.97 | 37.53% |

The 32K packed B300 run reached 40,096 real input tokens/s. Its 41 microbatches preserve all 62 chat boundaries and the same 1,047,006 supervised targets. The 64K run reached 40,311 real input tokens/s in 19 microbatches. The fused dense runs replace the expert input-gradient scatter with a per-token reduction. On the longest conversation, kernel launches fell from 77,918 to 2,891.

#### Memory per B300

Each replica holds 9.46 GiB of frozen MXFP4 expert values and scales and 3.36 GiB of other frozen BF16 parameters. With 1,990,656 trainable Q/V LoRA parameters, the FP32 master weights and gradients occupy 7.59 MiB each. The two FP32 AdamW moments occupy another 15.19 MiB. All weights, gradients and optimizer state together occupy 12.85 GiB. Across the full 1 Mi-token update, input IDs, position IDs and loss masks occupy 17 MiB, plus document offsets. Each backward pass releases that microbatch's activations. [Data layout](loom/token_file.py)

The largest actual packs in the single-B300 runs were 32,450 and 64,393 tokens. Peak PyTorch allocation rose from 91.48 to 168.23 GiB, or **2.46 MiB per additional concurrent token**. This two-point estimate includes saved activations and temporary workspace for the uncheckpointed execution path. The corresponding allocator reservation peaks were 128.60 and 173.78 GiB. For scale, one BF16 output of width 2,880 saved for each of four routed experts in 24 layers costs 540 KiB per token on its own. [Expert reduction](loom/kernels/mxfp4_moe.py)

The two-B300 replicated DDP runs used the same rank-8 Q/V adapters and fixed global update. With a 65,536-token cap per GPU, each rank ran 11 forward/backward passes. The update took 14.62 s at 33.34% whole-step BF16-equivalent MFU, with peak allocation of 167.92 and 159.40 GiB on the two ranks. At 131,072 tokens per GPU, checkpointing every decoder block reduced the peaks to 46.20 and 49.74 GiB. Each rank ran five passes, and the update took 19.71 s at 24.73% MFU.

### Rank-64 attention and expert LoRA on two B300s

Both runs trained all seven projections on the same 62 conversations. Each AdamW update consumed 1,047,068 real tokens in 1,048,576 tokens including padding. MFU uses 22.620 PFLOPs of useful work per update and a dense BF16 peak of 4.50 PFLOP/s across the two GPUs. The table gives the mean of two timed updates after one warmup. Layer checkpointing uses additional forward computation during backward.

| Token cap per GPU | Decoder checkpointing | Passes per GPU | Step s | Real inputs/s across both GPUs | Whole-step MFU | Peak allocated GiB per rank |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 65,536 | Off | 11 | 16.35 | 64,022 | **30.73%** | 227.86 / 216.52 |
| 131,072 | All 24 layers | 5 | 22.94 | 45,648 | **21.91%** | 69.79 / 74.91 |

At the 65,536 cap, two replicas together can process up to 131,072 tokens per forward/backward pass. At the 131,072 cap, rank 1's largest individual pack contained 131,058 tokens. In both runs the longest conversation was 32,444 tokens, with attention isolated at each conversation boundary.

### Matched packed runs

One GPU per run, with identical source bytes, 41 packed microbatches, FA4, fused experts and dense operations, a 2,048-row fused frozen head, and rank-8 Q/V LoRA. All three used the same 21.932 PFLOPs of useful work per update. Percentages use each GPU’s dense BF16 peak.

| GPU | Forward s | Backward s | Step s | Real inputs/s | Whole-step MFU | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 | 22.16 | 27.14 | 49.30 | 21,237 | 44.96% | 91.48 |
| B300 | 11.16 | 14.96 | 26.11 | 40,096 | 37.33% | 91.48 |
| GB200 | 11.22 | 14.67 | 25.89 | 40,440 | 33.88% | 91.48 |

The earlier fixed-length ShareGPT control used 128 microbatches of 16 independent 512-token rows, eager attention, a 512-row head chunk, and zero padding. It ran at 7,280 input tokens/s on H200, 8,812 on B300, and 5,633 on GB200. Its different sequence shape, attention backend, and activation checkpoint settings all affect throughput.

## Small synthetic H200 and Blackwell runs

One GPU per run with PyTorch 2.12.1, CUDA 13.2, the released GPT-OSS-20B weights in BF16, and rank-8 Q/V LoRA. Each update consumed two synthetic sequences of 256 and 128 tokens. The useful work estimate was 5.573 TFLOPs per update, with peak allocated memory of 41.21 GiB on each device. Times are means over ten updates after three warmups.

| GPU | Forward ms | Backward ms | Optimizer ms | Step ms | Real input tok/s | F+B MFU | Step MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 SXM | 385.3 | 433.8 | 2.5 | 824.6 | 466 | 0.688% | 0.683% |
| B300 SXM | 277.0 | 252.4 | 1.6 | 535.4 | 717 | 0.468% | 0.463% |
| GB200 | 738.0 | 676.7 | 2.7 | 1421.7 | 270 | 0.158% | 0.157% |

On H200, a second experiment held the optimizer batch at four 256-token sequences. Processing two sequences per microbatch cut mean step time from 2,097 ms to 1,168 ms and raised whole-step MFU from 0.717% to 1.288%. Both configurations accounted for 14.882 TFLOPs per update. These short runs exercise eager per-expert operations. Production sequence lengths, routing and fused kernels can change the comparison.

## Initial H100 measurements

One H100 80 GB using PyTorch 2.9.1 and CUDA 12.8, BF16 base, rank-8 attention LoRA, two microbatches of one sequence each (256 and 128 tokens), 3 warmups and 10 timed AdamW updates. Each step has 384 real input tokens and 382 supervised targets. The numbers include eager dispatch and use synthetic token IDs.

| Model / weights | Forward ms | Backward ms | Optimizer ms | Step ms | Real input tok/s/GPU | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-dense / random | 2.13 | 2.38 | 0.29 | 5.03 | 76,313 | 0.07 |
| tiny-moe / random | 4.30 | 5.49 | 0.27 | 10.29 | 37,330 | 0.07 |
| gpt-oss-tiny / random | 12.90 | 11.64 | 0.37 | 25.21 | 15,232 | 0.07 |
| gpt-oss-20b / random | 532.04 | 563.65 | 2.86 | 1104.75 | 348 | 41.22 |
| gpt-oss-20b / pretrained | 375.78 | 405.71 | 2.45 | 788.63 | 487 | 41.21 |
| deepseek-v3-tiny / random | 22.79 | 12.92 | 0.48 | 36.52 | 10,515 | 0.07 |

Padding the shorter tiny-MoE sequence added 128 input rows. The mean step took 11.08 ms with padding and 10.29 ms at native lengths. The routing histograms include both selected experts per processed row. A separate two-H100 smoke run exercised full training with DDP and the chunked head.

## Parallelism and next models

Loom starts at PP=1. Small, variable RL batches can have too few microbatches to fill a pipeline. Lequn Chen's Lotus design separates a dense mesh (replicated DP, FSDP, CP) from an expert mesh (expert FSDP, EP). It keeps expert dispatch inside a fast interconnect domain, shards expert weights across domains, and gathers KV for long-context attention. The trainer supports replicated DP, FSDP2 and KV all-gather CP. The attention benchmark also supports Ulysses for comparison. GPT-OSS can run expert-parallel dispatch on the same ranks as CP. Its shared gate/up A and down B factors receive gradients from all expert owners. Expert-local factors synchronize only across replicas of the same experts. PP and TP currently have degree one. The JSON reports the actual parallel degrees. [Chen's Lotus talk, slides 7–18 and 22–23](https://le.qun.ch/en/blog/2026/12/10/lotus-2611-agentsys/)

The next large-model milestones are a reduced DeepSeek-V4.1-Flash causal encoder/decoder with compressed sparse attention and a reduced Kimi-K3.1-Pro with KDA and gated sparse attention. Compare each against its reference on masked token scores, gradients and an update before scaling it. The full checkpoints need sharded model state and architecture-specific kernels. A captured rollout with the production routing distribution is the next workload for choosing between work on packing, grouped expert GEMMs, EP dispatch and recomputation. [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

## Testing

Install the development tools with `uv sync --extra dev`. Run **`pytest`** in that environment. CPU tests include multi-process Gloo checks for CP, EP, FSDP and checkpoint resume. [Pytest checks CUDA requirements](conftest.py) before each GPU test and skips unsupported cases. Use `pytest -rs` to see why a case skipped.

```bash
uv run pytest
uv run pytest -m 'not gpu'                 # CPU only
uv run pytest -m 'not gpu' -n 4            # Run the CPU suite in four pytest workers
uv run pytest -m gpu --collect-only -q     # List GPU cases, even on a CPU host
LOOM_GPU=H200 uv run modal run modal_test.py -q -rs
LOOM_GPU=B300:2 uv run modal run modal_test.py -m gpu -n 6 --maxschedchunk=1 -q -rs
LOOM_GPU=B300 uv run modal run modal_test.py loom/kernels/logprobs_test.py
```

The [Modal runner](modal_test.py) forwards pytest arguments to one node. The default request is one H200. Two peer-accessible B300s cover the two-GPU Blackwell tests. Optional dependencies and cached data can also affect which cases run.

Modal tests reuse CUDA driver, Inductor, QuACK, CuTe, FA4 and MoK caches through the `loom-test-kernels` Volume, separated by host architecture and GPU compute capability. Triton's many small files stay local to each host and are shared by its workers. Only grant write access to trusted code, since tests load executables from this cache.

The six-worker B300 command runs correctness tests concurrently on the same two GPUs. `--maxschedchunk=1` helps spread expensive tests across workers. Omit `-n` and `--maxschedchunk` for isolated runs. Use `--durations=10` to see the slowest cases, including worker startup and kernel compilation.

Distributed tests launch their own ranks. On Linux the CPU ranks share preloaded imports through a fork server. CUDA ranks use `spawn`. The peer MoE and CUDA graph tests each reuse one pair of ranks across their cases.

Keep tests beside the code they exercise in `*_test.py` files. Leave CPU cases unmarked. Use the single `gpu` mark on a test, a module (`pytestmark = pytest.mark.gpu`), or a parameter (`pytest.param("cuda", marks=pytest.mark.gpu)`). The `sm` tuple lists exact compute capabilities. The `sm_min` threshold is inclusive. Pytest checks each of the first `count` visible devices.

| Mark | Requirement |
| --- | --- |
| `@pytest.mark.gpu` | One CUDA GPU |
| `@pytest.mark.gpu(sm_min=90)` | Compute capability 9.0 or newer |
| `@pytest.mark.gpu(sm=(100, 103))` | Exactly SM100 or SM103 |
| `@pytest.mark.gpu(count=2)` | Two local CUDA GPUs |
| `@pytest.mark.gpu(count=2, sm=(100, 103))` | Two local GPUs, each SM100 or SM103 |

The distributed GPU tests use NCCL. Tests that exchange GPU memory directly request the `peer_store` fixture, which checks bidirectional access before spawning workers. Other two-GPU tests can run without peer access.

Run `ruff format` and `ruff check` before committing. The wheel, source distribution and training image exclude the tests.
