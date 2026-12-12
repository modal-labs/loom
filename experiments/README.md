# Gated MoE kernels

`loom.layers.routed_moe` is a shared MoE operator for standard SwiGLU, GPT-OSS clipped gating and softcapped SwiGLU. It infers the expert and intermediate sizes from the weights and top-k from the routing tensors. It runs locally by default. Pass an explicit process group for expert parallelism.

```python
import torch
from loom.layers import MoEActivation, routed_moe

# x [T,H], ids and scores [T,k], gate_up [E,2I,H], down [E,H,I].
# Build an interleaved bank once from separate gate and up checkpoint matrices.
gate_up = torch.stack((gate_weight, up_weight), dim=2).flatten(1, 2)
y = routed_moe(x, ids, scores, gate_up, down, activation=MoEActivation.SWIGLU)
```

| Activation | Formula for gate `g` and up `u` | Backends |
| --- | --- | --- |
| `swiglu` (default) | `silu(g) * u` | PyTorch, CuTe, scatter, persistent |
| `gpt_oss` | `g' * sigmoid(1.702*g') * (clamp(u,-7,7)+1)`, with `g'=min(g,7)` | PyTorch, CuTe, scatter |
| `softcapped_swiglu` | `4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)` | PyTorch, CuTe, scatter, persistent |

The PyTorch and CuTe paths accept optional per-expert projection biases and shared-outer LoRA. The CuTe forward/backward specialize the activation. Biased projections and native block-scaled projections use a separate fused pointwise activation kernel. The persistent provider takes bias-free banks and owns the entire dispatch and combine. Select it with `backend="persistent", persistent_plan=plan` after preparing the plan for the group and activation. The regular path chooses CuTe on SM100-series GPUs with QuACK installed and PyTorch elsewhere.

For training bias-free BF16 experts on a single Blackwell NVLink fabric, the scatter backend writes W13 input gradients straight into each source GPU's unique route slots and reduces top-k locally. It can also write W2 outputs to the same slots (`scatter_forward=True`, the default). Set it to `False` to use the regular peer gather for W2 and direct GEMM stores for W13 dX. The two choices share weights and workspace, so they can be compared on the same routes.

```python
from loom.kernels.scatter_moe import prepare_scatter_moe
from loom.layers import routed_moe

# Each rank calls prepare once and uses the plan serially on one CUDA stream.
plan = prepare_scatter_moe(
    group, x.device, tokens=x.size(0), topk=ids.size(1), hidden=x.size(1),
    experts_per_rank=gate_up.size(0), capacity=max_incoming_rows,
)
try:
    y = routed_moe(x, ids, scores, gate_up, down, group=group, backend="scatter",
                   scatter_plan=plan, activation="softcapped_swiglu",
                   kernel_options={"scatter_forward": False})
    y.backward(dy)
finally:
    plan.close()  # Collective, after the last backward and CUDA graph replay.
```

The plan fixes the source token count per rank and top-k. Its capacity bounds all routed rows received by any one rank. The planner checks this limit on-device on every replay. For unconstrained routing, `group.size() * tokens * topk` always suffices. A smaller bound needs a balancing guarantee or headroom for skew. Exceeding it raises a device assertion. This backend requires CUDA FABRIC handle sharing, FP32 scores, and BF16 inputs and expert weights; the trainable parameters include both expert projections.

## Inkling 2 Small workload

The Inkling text model has 384 routed experts, top-8 routing, hidden size 4,608 and expert intermediate size 2,304. The layer stores gate and up rows interleaved and applies Inkling's softcapped SwiGLU. EP16 assigns 24 experts to each GPU. At 65,536 **source tokens** per GPU there are 1,048,576 source tokens globally and an average of 524,288 **routed rows** per GPU. These benchmarks generate seeded activations, weights, routes and upstream gradients. They time one layer. Router scoring, attention, the other 47 layers and the optimizer are outside the timer. [Pinned model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json)

## Run on Modal

Use a Modal account with GB200 access and the Modal CLI. Outputs are local files. The 16-GPU launcher requests four four-GPU nodes on one NVLink fabric and checks the fabric metadata. Use `LOOM_EP_ONE_FABRIC=0` to reproduce unconstrained RDMA placement.

```bash
# Inspect grouped GEMMs, autotuning candidates, and CUDA launch grids on one GB200.
modal run experiments/modal_moe.py --rows 65536 --skew --storage nvfp4 \
    --lora-rank 64 --tiles 256x256x2x1 --schedules base adapter adapter-stream \
    --profile-launches --warmup 2 --steps 7 --output benchmarks/local.json

# Use native NVFP4 Tensor Core forward and MXFP8 dX, with BF16 LoRA.
modal run experiments/modal_moe.py --rows 32768 --skew --storage nvfp4 \
    --native-blockscaled --lora-rank 64 --seed 547 --profile-launches \
    --warmup 3 --steps 5 --output benchmarks/nvfp4.json

# Train FP32 base and adapter masters using native MXFP8 forward, dX and dW.
modal run experiments/modal_moe.py --rows 32768 --skew --storage mxfp8 \
    --native-blockscaled --train-base --lora-rank 64 --profile-launches \
    --warmup 3 --steps 6 --output benchmarks/mxfp8-training.json

# Four nodes, EP16, 2^20 source tokens. Profiles the last provider and schedule.
modal run experiments/modal_moe_ep.py --tokens-per-rank 65536 --lora-rank 64 \
    --storage nvfp4 --providers adapter,blockscaled --schedules serial,pipeline \
    --wire-dtype bf16 --warmup 2 --steps 7 --output benchmarks/ep16.json \
    --trace-output benchmarks/ep16-rank0.json.gz
```

Set `--wire-dtype fp8` to test scaled E4M3 transfer in both directions. The FP8 benchmark reports output, input, router-score and individual LoRA gradient errors against the BF16-wire/BF16-compute reference, in addition to the same-precision scheduling comparison. Use `--trace-activities cuda` for CUDA-only events, or add `--trace-stacks` to the default CPU+CUDA trace. Profiling runs after timing. Eager CPU+CUDA captures can include Python call stacks. A CUDA graph replay shows the host launch and the device kernels in the captured graph. Open the compressed Chrome trace in Perfetto.

## Compute and communication

- `loom.layers.moe.routed_moe` accepts BF16 states, top-k IDs, differentiable route scores and two local expert banks. Gate A and up A are shared across experts. Loom projects them once per source token, communicates the reduced rows and uses the expert-specific gate/up B matrices after dispatch. Down A is per expert and down B is shared. FP32 adapter masters are cast to BF16 for compute. Call `reduce_shared_lora_grads` once per accumulated update. Each EP rank must enter the same collectives with matching gradient requirements.
- `serial` projects shared A before dispatch. `overlap` runs A on a second stream while the wide rows travel. `pipeline` also dispatches the reduced rows on that stream and lets the main stream launch the base gate/up projection before joining the adapter branch. `packed` concatenates states and reduced rows into a single message. Each stream records the lifetime of tensors it consumes.
- `loom.kernels.cute_moe.routed_mlp` uses QuACK CuTeDSL grouped GEMMs. Loom supplies the interleaved gate/up activation epilogue and the down-projection input-gradient epilogue, including the softcap derivative. The adapter epilogue combines gate B and up B into one rank-2r expansion. The rank-local kernel can also train BF16 base weights with `--train-base`. Frozen low-precision banks with rank zero compute input gradients only.
- `InklingPackedWeight` preserves the released NVFP4 or MXFP8 codes and scales. The `native`, `cute` and `adapter` EP providers decode those weights for BF16 GEMMs. The `blockscaled` provider runs NVFP4 A4W4 or MXFP8 A8W8 Tensor Core forward according to the selected storage. It precomputes transposed MXFP8 weights for dX and dynamically quantizes the upstream rows. NVFP4 activation quantization uses Four Over Six MAE. The dX quantizer uses deterministic rounding. Inkling's published training recipe uses stochastic backward quantization. The release uses NVFP4 experts in layers 0–39 and MXFP8 in layers 40–47. [Checkpoint precision manifest](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/hf_quant_config.json) · [Training recipe](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)
- All MFUs use 2.5 dense BF16 PFLOP/s per GB200, counting useful model GEMMs. For frozen base weights this includes the forward projections and input adjoints. For trainable LoRA it includes forward, input adjoints and factor gradients. Distributed timings use the median of the slowest rank's interval per sample, including both directions of all-to-all and the shared-factor gradient sums. The single-GPU replay computes shared A per routed row. Its FLOP count reflects that extra work. Independent forward, backward and combined medians need not add. [NVIDIA GB200 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)

### Frozen NVFP4 experts with LoRA

Prepare the two frozen expert banks once on their owning GPU. Pass each projection's packed codes, block scales, per-expert amax and outer-scale denominator from the checkpoint. Preparation keeps the forward codes and makes a transposed MXFP8 operand for the input gradient. Keep the six adapter tensors as FP32 parameters in the optimizer. The local kernels cast them to BF16 for computation.

```python
from loom.kernels.blockscaled_moe import NativeNVFP4Weight
from loom.kernels.inkling_quant import InklingPackedWeight
from loom.layers import routed_moe
from loom.layers.moe import reduce_shared_lora_grads

def frozen_projection(values, scales, amax, denominator):
    packed = InklingPackedWeight.from_checkpoint(
        "nvfp4", values, scales, amax=amax, outer_scale_denominator=denominator
    )
    return NativeNVFP4Weight.prepare(packed)

# w13 and w2 are prepared by frozen_projection. ep_group is None for local use.
factors = (gate_A, gate_B, up_A, up_B, down_A, down_B)
y = routed_moe(x, ids, scores, w13, w2, activation="softcapped_swiglu",
               backend="cute", group=ep_group, lora=factors)
y.backward(upstream)
# Once per optimizer update, after all microbatches.
reduce_shared_lora_grads(factors, ep_group)
optimizer.step()
```

A GB200 checkpoint smoke test loaded experts 0 and 1 of layer 0 directly from the published Inkling-2-Small safetensors shard. With 257 generated hidden states it ran forward/backward and an AdamW update, changed all six FP32 adapter factors and verified the packed base codes byte-for-byte. Native NVFP4 output and dX differed by 14.33% and 10.08% relative L2 from BF16 computation on the decoded weights in this fixture. [Checkpoint revision](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) · [Real-weight optimizer check](https://modal.com/apps/modal-labs/main/ap-AdwwlN51BrG3Ek0gq4dw8n)

## Rank-local measurements

| GB200 workload | Forward | Backward | Combined | BF16 MFU |
| --- | ---: | ---: | ---: | ---: |
| 524,288 balanced rows, rank 64, packed NVFP4 with PyTorch BF16 GEMMs | 33.79 ms | 39.46 ms | 73.16 ms | 38.80% |
| Same workload, CuTe adapter epilogue, A on the main stream | 32.45 ms | 31.45 ms | 63.90 ms | 44.42% |
| Same workload, CuTe adapter epilogue, A on its own stream | 30.26 ms | 31.87 ms | 61.58 ms | 46.10% |
| 32,768 skewed rows, rank 64, native NVFP4 forward and MXFP8 dX | 2.27 ms | 1.95 ms | 4.22 ms | 42.00% |
| 32,768 skewed rows, rank 64, trainable FP32 masters cast to BF16 | 2.68 ms | 5.74 ms | 8.42 ms | 30.99% |
| Same trainable masters, native MXFP8 forward, dX and dW | 3.45 ms | 3.34 ms | 6.79 ms | 38.41% |

At 32,768 routed rows, the native NVFP4 gate/up and down forward GEMMs each launched 5,436 CTAs on 152 SMs, or 35.76 launched CTAs/SM. Their profiled kernel times were 0.284 and 0.178 ms. The profiler reports actual launch grids. The tile-based wave estimate separately assumes one resident CTA per SM and omits cluster padding and tail scheduling. Achieved occupancy requires hardware counters. [Balanced replay](https://modal.com/apps/modal-labs/main/ap-TMKQ1Qip7ZJApumRlYjsz7) · [Native NVFP4 replay](https://modal.com/apps/modal-labs/main/ap-tI5VcfErFlH4lx8BTlGJ0s)

A separate 524,288-row balanced replay timed the frozen MXFP8 expert layer after dispatch, with the shared rank-64 A projections already available. Tiling the activation cast across 16 rows and 512 columns and vectorizing the gate/up activation reduced forward/backward from 25.07/27.83 ms to 18.55/21.28 ms. The combined median fell from 53.48 to 39.65 ms across eight alternating pairs (51.69% to 69.72% dense BF16 MFU for the local expert work). The gate uses hardware FP32 tanh in forward and a higher-accuracy tanh in backward to retain the small derivative near saturation. Relative L2 differences were 0.071% for output, zero for dX and at most 0.128% across adapter gradients. Eight alternatives to the default QuACK tile showed no consistent improvement. [Paired run](https://modal.com/apps/modal-labs/main/ap-ew2cciJi3mgZDOu1PA767O) · [GEMM tile sweep](https://modal.com/apps/modal-labs/main/ap-5seUVyt0q6Icqj2LbvDZvX)

### Trainable MXFP8 experts

Wrap each optimizer-owned FP32 bank in `loom.kernels.mxfp8_training.MXFP8TrainingWeight` and pass the two wrappers to `routed_moe(..., backend="cute")`. This Blackwell path requires both projection widths divisible by 32. On each forward it casts the master once with one E8M0 scale per 32×32 weight tile. The dX operand transposes those same E4M3 codes and repacks the scales. Forward X and backward dY use 1×32 horizontal scales. For dW it saves vertically quantized X and quantizes dY vertically with a separate scale per 32 rows of each expert and column. It zero-pads the last group within each expert. The grouped dW GEMM writes FP32 gradients directly. A frozen master skips vertical quantization and dW. All base casts use deterministic nearest-even rounding, and optional LoRA computes in BF16.

The 32,768-row trainable comparison includes weight casts from identical masters in both timers and six measured forward/backward pairs. Output and dX relative L2 differences from BF16 were 6.41% and 6.60%. Independent projection tests compare to explicitly quantized operands, including empty experts, groups crossing a 32-row boundary and optimizer mutations. [Full training replay](https://modal.com/apps/modal-labs/main/ap-O6LctLer4iUE7OOVmJo7Kc) · [Quantized-operand tests](https://modal.com/apps/modal-labs/main/ap-fYz0j5uFClDXdsXUxbjPXV)

At EP16 with random top-8 routing and 1,048,576 source tokens, the fully trainable MXFP8 layer took 55.18 ms forward, 61.20 ms backward and 115.21 ms combined (34.79% dense BF16 MFU). The BF16 CuTe comparison took 122.59 ms combined from the same FP32 masters. Both timings include weight casts, BF16 communication and the two base-weight gradients. Across output and four gradient tensors, native MXFP8 differed by at most 6.80% relative L2 from the BF16 PyTorch reference. [Seven-sample EP16 run](https://modal.com/apps/modal-labs/main/ap-omrGiykxfiVcIHD99TVAp9)

```sh
modal run experiments/modal_moe_ep.py --tokens-per-rank 65536 --lora-rank 0 \
    --train-base --storage mxfp8 --providers cute,blockscaled --warmup 2 --steps 7 \
    --output benchmarks/mxfp8-ep16-full.json
```

## Scheduling and peer traffic

A rank-0 CUPTI trace shows the shared gate/up A GEMM taking 0.127 ms, entirely inside the 58.36 ms NCCL dispatch on a different stream on the unconstrained four-host placement. A second grid dimension is optional for independent A work. The main stream waits at the first consumer of the reduced rows. Explicit single-fabric placement reduced the 1Mi rank-64 BF16-compute layer from 322.53 ms to 128.26 ms on the earlier routing implementation. Replacing backward scatter-adds with inverse gathers, and fusing the contiguous hidden-channel reductions across top-k, further reduced routing time. [CUDA overlap trace](https://frontier.tail5292b.ts.net/traces/tr-LtymMeawWabm) · [Single-fabric measurements](https://modal.com/apps/modal-labs/main/ap-V8HmeQvWrL698EMs1vjZCZ)

The FP8 wire option quantizes the entire transmitted row to E4M3 with one FP32 scale. In the single-fabric run, native NVFP4 forward/MXFP8 dX with this wire took 137.81 ms in serial and 142.47 ms pipelined. The BF16-wire runs took 122.10 and 118.79 ms respectively. FP8 wire draws its own per-row scales in backward. Relative to decoded BF16 GEMMs and BF16 communication, its output and dX differed by 11.58% and 9.07% in the native-compute run. The standard setting is BF16 communication. [FP8 wire run](https://modal.com/apps/modal-labs/main/ap-SvQcuTXfHoRGL0f3EFvo0C)

With native NVFP4 frozen weights, BF16 rank-64 adapters and MXFP8 dX, splitting each source batch into two chunks measured **47.22 ms forward, 43.53 ms backward and 90.81 ms combined (30.55% dense BF16 MFU)** on EP16. The single-chunk combined median was 95.62 ms. This run used random distinct top-8 routes, three warmups and nine measurements. Output, dX and router-score gradients matched the single-chunk native path exactly. The largest relative L2 difference across the six adapter gradients was 0.24%. Against BF16 math on the same decoded base, the native path differed by 10.96% for output and 8.17% for dX. The captured rank-0 trace contains 250 CUDA kernels. [Paired run](https://modal.com/apps/modal-labs/main/ap-nQ37Lik7ZDzECIuoFgDSHD) · [CPU and CUDA trace](https://frontier.tail5292b.ts.net/traces/tr-h1dLX9NPnuqY)

## Rounding state

`RoundingGenerator` holds a 64-bit key and 64-bit Philox block counter on the chosen device. Each reservation advances the counter by `ceil(num_values/4)`. Reserve once for a logical operation and reuse the reservation during recomputation. A CUDA graph executes the atomic reservation again on each replay. Use `reservation.snapshot()` to retain a particular launch's reservation past the next replay. Concurrent streams reserve disjoint ranges. Deterministic assignment to individual consumers requires a fixed ordering or a separate generator per stream.

```python
from loom.kernels.rounding_rng import RoundingGenerator

rng = RoundingGenerator(seed=1234, device="cuda")
reservation = rng.reserve(4096)
uniforms = reservation.uniform((128, 32))
```

Pass `rounding_rng=rng` to `TrainingState` when saving and loading DCP checkpoints. Each rank restores its own cursor, even when uneven routes consume different numbers of draws. The current MXFP8 quantizers use deterministic rounding. The reservation API is ready for a stochastic backward quantizer.

## Other activation families

The GPT-OSS-20B shape replay uses hidden and expert widths of 2,880, clipped gating with offset, and both expert biases. At two local experts and 32,768 routed rows with rank-64 adapters it took 2.02 ms forward and 1.97 ms backward (34.72% BF16 MFU). The Qwen3-30B-A3B replay uses standard SwiGLU, widths 2,048 and 768, and eight local experts. It took 0.827 ms forward and 1.018 ms backward (15.49%). Both use generated BF16 weights. The trainer's `--experts cute` flag also runs through the GPT-OSS model with its checkpoint keys intact. A separate tiny-model test checked eager parity and completed an optimizer update. [GPT-OSS local replay](https://modal.com/apps/modal-labs/main/ap-3x44rMTJEU3g4Up7NgOO06) · [Qwen local replay](https://modal.com/apps/modal-labs/main/ap-Xf9rYPRb9nwQ3rTWJVh6lQ) · [GPT-OSS trainer test](https://modal.com/apps/modal-labs/main/ap-qc6IlA64QFPpI3MS6bOung)

## Head-to-head benchmarks

The paired MoK runner times Loom's grouped kernels and NVIDIA's persistent CuTe MoK on the same allocation, with identical inputs, route scores, FP32 rank-64 factors, upstream gradients and shared-factor reductions. It rotates provider order each round, checks every gradient against PyTorch and reports the maximum-rank time for each interval. MoK merges adapters into effective expert matrices and computes dense expert weight gradients. Loom's unmerged path applies the low-rank factors separately. Both timers include their respective work and use identical useful-FLOP numerators. Native MXFP8 merging rounds effective weights differently from unmerged LoRA. [CuTe MoK API](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/cutemok)

```bash
modal run experiments/modal_inkling_persistent.py --gpus 16 --tokens 65536 \
    --storage nvfp4 --precision bf16 --lora-rank 64 --compare-loom \
    --loom-schedules serial pipeline --comm-sms 40x28 --warmup 2 --steps 9 \
    --output benchmarks/paired-bf16.json

modal run experiments/modal_dist_moe_compare.py --gpus 16 --tokens 65536 \
    --experts 384 --activation softcapped_swiglu --steps 7 \
    --output benchmarks/dist-moe.json
```

At 1Mi source tokens, the BF16-compute comparison with frozen NVFP4 storage measured 55.53 ms forward, 52.16 ms backward and 107.59 ms combined for Loom's unmerged pipeline. MoK with 40 forward and 28 backward communication SMs took 34.73, 70.77 and 107.11 ms respectively. Loom's paired median total was within 0.45% of MoK. The largest relative L2 difference between the implementations across output and eight gradient tensors was 0.71%. [MoK BF16 trace](https://frontier.tail5292b.ts.net/traces/tr-vRXR5gCH2JRC)

Loom also supports preparing effective weights once per forward/backward and using them for multiple expert-parallel chunks. `loom.kernels.merged_moe.prepare_merged` forms the effective weights on a side stream while Loom dispatches the input. MXFP8 forward and dX use independently row-quantized views in their respective GEMM orientations, with both views packed in one kernel. The backward contracts low-rank factor gradients directly. Pass the returned `local_mlp` and `lora=None` to each routing call, then reduce the replicated factor gradients after accumulation. The paired runner includes the merge, the two casts, communication, and gradient reductions in its timing.

```bash
modal run experiments/modal_inkling_persistent.py --gpus 16 --tokens 65536 \
    --storage mxfp8 --precision mxfp8 --lora-rank 64 --compare-loom \
    --loom-schedules pipeline --loom-chunks 2 --merged-chunks 1 2 3 4 \
    --comm-sms 40x28 --warmup 1 --steps 7 --output benchmarks/paired-mxfp8.json
```

Each precision below used one EP16 allocation for all providers and 1,048,576 source tokens. We report separate medians for each phase and the complete forward/backward. The BF16 run used NVFP4 frozen storage. The native MXFP8 run used MXFP8 frozen storage. Both used FP32 rank-64 adapter parameters.

| Compute | Provider | Forward ms | Backward ms | Combined ms | BF16-equivalent MFU |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | MoK 40×28 | 37.40 | 73.46 | 109.36 | 25.36% |
| BF16 | Loom unmerged, two chunks | 50.76 | 50.01 | 100.20 | 27.68% |
| BF16 | Loom merged, two chunks | 41.55 | 49.17 | 89.97 | 30.83% |
| MXFP8 | MoK 32×20 | 30.65 | 51.72 | 82.19 | 33.75% |
| MXFP8 | Loom unmerged, two chunks | 39.15 | 44.95 | 84.04 | 33.01% |
| MXFP8 | Loom merged, two chunks | 37.82 | 43.58 | 80.77 | 34.34% |

The largest relative L2 difference between merged Loom and MoK across output, input gradient, router gradient and six factor gradients was 0.53% for BF16 and 5.49% for MXFP8. Incremental PyTorch peak allocation in the MXFP8 run was 26.91 GiB for merged Loom and 10.74 GiB for MoK. Both measurements exclude the shared persistent plan and external NCCL allocations. Both runs used eleven measured rounds. The MXFP8 run swept 40×28, 32×20 and 48×36 MoK communication SMs. A separate sweep of one to four Loom chunks also found two fastest at 80.47 ms. [BF16 run](https://modal.com/apps/modal-labs/main/ap-PUqNYdgdJwjBlw54Ix7qxG) · [MXFP8 run](https://modal.com/apps/modal-labs/main/ap-mVsPgiWAJOlICwHAGDgtXu) · [Chunk sweep](https://modal.com/apps/modal-labs/main/ap-SQmtAUQXOpAGjW54zX0bWU)

For BF16 merged weights, Loom fuses the gate activation into W13 forward and its adjoint into W2 backward. Across 12 alternating rank-local pairs at 524,288 routed rows, this reduced the median forward/backward time from 60.12 ms to 54.36 ms. Output was bit-identical and the maximum relative L2 difference across gradients was 0.14%. Add `--trace-provider loom-merged-2 --trace-output benchmarks/merged-rank0.json.gz` to profile an EP run after timing. [Fused epilogue comparison](https://modal.com/apps/modal-labs/main/ap-JNV497jKDoPETqZBMwzQHy) · [BF16 trace](https://frontier.tail5292b.ts.net/traces/tr-E8li1r2pxw6A) · [MXFP8 trace](https://frontier.tail5292b.ts.net/traces/tr-PZ-zqYGhnjg8)

### Meta Dist-MoE

The paired runner pins Meta's Dist-MoE implementation and measures the complete expert-parallel gated layer on 16 GB200 GPUs in a single NVLink fabric. Each rank supplies 65,536 hidden states and top-8 assignments. The 384 experts have hidden width 4,608 and intermediate width 2,304. These are seeded synthetic layer inputs. Timings include planning, dispatch, the expert MLP, combine and adjoints. The router's top-k selection, attention and optimizer are outside this measurement. Each trial takes the slowest rank's forward, backward and combined intervals independently. MFU uses the median combined interval and 2.5 PFLOP/s dense BF16 per GPU. [Dist-MoE source revision](https://github.com/meta-pytorch/dist_moe/tree/aebc6d1170c1e41203c6a4339504acb2f0cbbf97)

**Fully trainable BF16 experts.** Both implementations compute dX, dScores, dW13 and dW2. A common PyTorch reference validates the output and all four gradients. Random top-8 routing without replacement reached 6.50 distinct owner ranks per source token.

| Routing | Implementation | Forward ms | Backward ms | Combined ms | BF16 MFU |
| --- | --- | ---: | ---: | ---: | ---: |
| Random top-8 | Loom direct peer, eager | 45.06 | 63.43 | 109.14 | 36.7% |
| Random top-8 | Dist-MoE, eager | 33.89 | 57.17 | 90.97 | 44.1% |
| Random top-8 | Dist-MoE, CUDA graph | 30.97 | 58.84 | 88.66 | 45.2% |
| Owner-local cyclic top-8 | Loom coalesced copies, eager | 31.84 | 51.82 | 83.60 | 47.9% |
| Owner-local cyclic top-8 | Dist-MoE, CUDA graph | 33.25 | 60.51 | 93.74 | 42.8% |

The random-route run used 11 paired samples after three warmups. Loom's direct-peer path took 23.1% longer than the graphed reference. Coalescing sends each source row once per selected owner and combines contributions there before returning a partial sum. The cyclic fixture places all eight selected experts on one owner and makes that optimization 10.8% faster than the graphed reference. On random routing, coalescing took 121.50 ms. Outputs and gradients for CUDA graph replay were also checked after permuting entire token routes. [Random-route run](https://modal.com/apps/modal-labs/main/ap-8nwRdLiifGUAx742owB1Hp) · [Cyclic-route run](https://modal.com/apps/modal-labs/main/ap-46kOPn6lhPqWlXoAJyUGDw) · [Random coalescing run](https://modal.com/apps/modal-labs/main/ap-KsbIebz0CJRgTGQQupcBTn)

The direct-peer path now starts each receiver's reads at its own rank within each expert, and reads wider slices for the 4,608-channel input and upstream gradient. With random routes on one EP16 allocation, the original and updated paths measured 113.92 and 111.44 ms for the full layer (35.18% and 35.96% BF16-equivalent MFU). The update was faster in 22 of 31 paired rounds. [Direct-peer comparison](https://modal.com/apps/modal-labs/main/ap-6WHP3SG3Yn2LFpDTnSNWak) · [CPU and CUDA trace](https://frontier.tail5292b.ts.net/traces/tr-VEG4xZ9gCmNf)

```sh
modal run experiments/modal_dist_moe_compare.py --gpus 16 --tokens 65536 --experts 384 \
  --routing random --providers dist_moe,peergraph,owner --graph-providers peergraph,dist_moe \
  --steps 11 --output benchmarks/modal-gb200/dist-moe-full.json
```

The fused BF16 backend writes W2 outputs and W13 input gradients directly to source-owned slots through the GEMM epilogue. The final random-route run rotated three complete forward/backward steps in each of 11 measurement rounds. The vendor graph and Loom graph both stayed resident. Each implementation reread route metadata on the GPU. Changing the routes reproduced all five eager tensors exactly in both graphs.

| Fully trainable BF16, random top-8 | Forward ms | Backward ms | Combined ms | BF16 MFU |
| --- | ---: | ---: | ---: | ---: |
| Loom fused scatter, CUDA graph | 39.58 | 56.74 | 96.37 | 41.59% |
| Dist-MoE, interleaved eager | 33.94 | 60.45 | 94.23 | 42.53% |
| Dist-MoE, interleaved CUDA graph | 31.87 | 61.13 | 92.41 | 43.37% |

Loom took **4.25% longer than the vendor graph and 4.08% longer than vendor eager**, using the median within-round latency ratios. Against the vendor graph, Loom forward took 24.2% longer and backward took 7.2% less time. The maximum relative L2 error over output and gradients was 0.000760 for Loom. A separate measurement window with scattering confined to W13 input gradients achieved 97.80 ms for Loom and 91.05 ms for the vendor graph. Comparing the fastest medians across the two windows gives a 5.85% gap. The CUDA fabric slot allocation uses 4.5 GiB of physical GPU memory per rank, outside the PyTorch caching allocator. [Full BF16 three-way comparison](https://modal.com/apps/modal-labs/main/ap-XEXXEptDkwfJ33UODSKMWb)

```sh
modal run experiments/modal_dist_moe_compare.py --gpus 16 --tokens 65536 --experts 384 \
  --routing random --providers dist_moe,scatter,scatter_dX,peergraph \
  --graph-providers dist_moe,scatter,scatter_dX --pair-graph-with dist_moe_both \
  --warmup 3 --steps 11 --output benchmarks/modal-gb200/dist-moe-full-scatter.json
```

Add `--trace-provider scatter --trace-output benchmarks/modal-gb200/scatter-rank0.json.gz` to export one additional rank-zero step after timing. A provider selected for capture exports its graph replay. An eager-only provider exports its ordinary forward and backward. Select `--trace-activities cpu,cuda` or `cuda`. With CPU activity enabled, `--trace-stacks` records host launch stacks. A graph replay's CPU stack points to the graph launch. The published CPU+CUDA trace contains 93 CUDA kernels and the actual CUDA graph launch on rank zero. Its separate three-round timing check recorded 94.58 ms for Loom. The median paired ratios were 1.009 against vendor eager and 1.077 against the vendor graph. [Open the scatter replay in Perfetto](https://frontier.tail5292b.ts.net/traces/tr-8KeFvZNGcGw3) · [Trace run](https://modal.com/apps/modal-labs/main/ap-xvASEEUutlGRG9pj4rhEeg)

**Rank-64 LoRA on frozen NVFP4 experts.** The paired fixture quantizes the same generated BF16 expert banks into Inkling's packed NVFP4 layout before timing. Every forward decodes both frozen banks and forms BF16 effective weights from six FP32 adapter masters. The adapters start with nonzero values so every factor receives a gradient. Each expert has its own gate/up B and down A. Gate/up A and down B are shared across all 384 experts. Both implementations include the three FP32 gradient all-reduces. The Dist-MoE wrapper differentiates through its dense expert weight gradients to all six factors. Loom computes factor gradients using rank-sized projections. The common PyTorch reference checks the layer output, dX, dScores and each factor gradient. The useful-FLOP count is 69.35 TFLOPs per participating GPU for this shape. BF16-equivalent MFU counts the same useful work for both implementations.

With 1,048,576 source tokens and random top-8 routing, isolated decode of both expert banks took 0.97 ms. Decode plus weight merging took 2.05 ms for Dist-MoE and 1.96 ms for Loom. The full-layer forward timings include that work. The initial Loom merged graph took 94.83 ms, including 43.51 ms forward and 51.37 ms backward. Dist-MoE took 94.05 ms graphed and 86.01 ms eager. Loom's maximum relative L2 errors were 0.00079 for the output, 0.00012 for dX, 0.00047 for dScores and 0.00364 across the six adapter gradients. Both graphs matched their eager results exactly after changing route assignments. [Rank-64 paired run](https://modal.com/apps/modal-labs/main/ap-Hy3FFOA3yYvrF4WOcfXWtb)

Loom then fused the gate activation into W13 forward and its adjoint into W2's input-gradient GEMM. The next run alternated each CUDA graph replay with a complete eager Dist-MoE call, reversing the order every round. Both still decoded frozen NVFP4 experts, merged adapters, computed every gradient, and reduced the three shared factors. Each row below has 11 paired samples. The ratio column takes the median of the 11 within-round latency ratios.

| Loom schedule, random rank-64 LoRA | Loom forward / backward / combined ms | Interleaved Dist-MoE eager forward / backward / combined ms | Median paired Loom / Dist-MoE time | Loom BF16 MFU |
| --- | --- | --- | ---: | ---: |
| Dynamic peer graph, one chunk | 43.13 / 49.18 / 92.19 | 33.39 / 56.76 / 90.61 | 1.024 | 30.09% |
| Dynamic peer graph, two chunks | 44.52 / 49.79 / 94.60 | 33.47 / 59.02 / 93.55 | 1.028 | 29.32% |
| Dynamic peer graph, three chunks | 44.14 / 50.99 / 95.19 | 33.21 / 57.26 / 91.01 | 1.037 | 29.14% |

On the one/two-chunk allocation Loom's 92.19 ms replay was 4.25% slower than the fastest measured Dist-MoE configuration, its 88.44 ms eager result in the initial alternating-provider sweep. One chunk reached 30% BF16-equivalent MFU. All nine graph outputs matched eager exactly before and after a whole-token permutation of the routes. In direct graph-versus-eager tests of Dist-MoE itself, the median paired latency ratios were 0.989 and 1.004 across the two allocations. The earlier larger difference depended on the measurement phase. [One- and two-chunk A/B](https://modal.com/apps/modal-labs/main/ap-5yv7M4qddgiXwOdVSnzviO) · [Three-chunk A/B](https://modal.com/apps/modal-labs/main/ap-ulW42DOXKAw9rUHaDMSbRR)

```sh
modal run experiments/modal_dist_moe_compare.py --gpus 16 --tokens 65536 --experts 384 \
  --routing random --lora-rank 64 --providers dist_moe,peergraph,merged_graph2 \
  --graph-providers merged_graph2,peergraph,dist_moe --pair-graph-with dist_moe \
  --warmup 3 --steps 11 --output benchmarks/modal-gb200/dist-moe-lora64.json
```
