# Loom

Loom is a multi-LoRA training backend for [Spindle](https://github.com/modal-labs/spindle).

## Philosophy

- Use replicated data parallelism today and design for FSDP, EP and CP.
- Always LoRA-first, and use combined batches with masks.
- Keep model architectures independent from each other.
- Focus on Blackwell performance (B200/B300, GB200/GB300).

## Gated expert kernels

Loom shares one routed MoE operator across standard SwiGLU, GPT-OSS clipped gates and Inkling softcaps. Frozen NVFP4 expert banks support BF16 LoRA with FP32 adapter masters. Trainable MXFP8 expert banks use FP32 masters and 32×32 weight scales. Both support expert-parallel dispatch on Blackwell. The Modal experiments time forward and backward on either one GB200 or a 16-GPU NVLink fabric. [Kernels, measurements and reproduction commands](experiments/README.md)

## Run a benchmark

The current benchmark runs on one GPU or replicated DDP. FSDP, EP and CP are the sharding targets for larger models.

```bash
python -m pip install -e .
python -m loom.bench --model tiny-dense --device cpu --microbatches 2 --seq-len 128,64
```

The standard Modal benchmark uses variable-length ShareGPT sequences and exactly **1,048,576 (2²⁰) token slots per optimizer update, including padding**. Set the context cap once when generating the batch. Prepare it locally and replay the same file on every GPU. Authenticate with `modal setup` if needed. The launcher uploads the token file and its provenance manifest, builds the image with the model provider, and writes the report to the local `--output` path.

```bash
python -m pip install -e '.[data,modal]'
python -m loom.prepare_data --context-length 32768 --output .bench-data/sharegpt-long.npz
LOOM_GPU=B300:2 modal run modal_bench.py --model gpt-oss-20b --weights pretrained \
    --token-file .bench-data/sharegpt-long.npz \
    --microbatch-size 1 --pack-tokens 131072 --lora-scope all --lora-rank 64 \
    --expert-weights mxfp4 --experts fused --checkpoint-layers \
    --head-backend fused --head-chunk-size 2048 --attention fa4 --fuse-dense \
    --warmup 1 --steps 2 --output result.json

LOOM_GPU=H200:2 modal run modal_bench.py --model tiny-moe --microbatches 2 \
    --seq-len 64,32 --lora-rank 0 --head-chunk-size 32 --output ddp.json
```

The default Modal request is one H200. Use `LOOM_GPU=B300` for Blackwell Ultra. For a workspace with access to the GB200 pool, `LOOM_GPU=GB200` selects the Grace ARM64 image. The H200 and Blackwell recipes pin PyTorch 2.12.1 with CUDA 13.2. Multi-GPU launches use one `torchrun` process per GPU with replicated DDP. Every replica must fit the model. The released GPT-OSS-20B experts occupy 9.46 GiB of packed blocks and scales per replica. A run with BF16-resident experts needs about 39 GiB for all base weights. The benchmark defaults to rank-8 LoRA on presets. Use `--lora-rank 0` for full training. Custom factories default to full training and can declare their own adapter targets. [Modal GPU configuration](https://modal.com/docs/guide/gpu)

| Preset | Workload |
| --- | --- |
| `tiny-dense` | Two causal Transformer blocks with PyTorch scaled dot-product attention |
| `tiny-moe` | Same attention, four feed-forward experts, top-2 routing |
| `gpt-oss-tiny` | Small GPT-OSS with attention sinks and alternating full/sliding attention |
| `gpt-oss-20b` | Published 24-layer, 32-expert architecture. Pretrained LoRA runs keep the released expert weights packed in MXFP4 |
| `deepseek-v3-tiny` | Two DeepSeek-V3 blocks exercising compressed Q/KV, grouped routing and a shared expert |

All presets default to random weights. Install `.[models,pretrained]` locally for released weights and `.[fa4-cu13]` for the CUDA 13 FlashAttention-4 backend. The pinned Modal image includes both. The loader streams the original packed expert tensors from safetensors. Attention, embeddings, the output head and expert biases use BF16. LoRA uses FP32 master parameters, gradients and AdamW moments. The standard B300 recipe uses BF16 for adapter matrix multiplies. [GPT-OSS configuration](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json)

On GPT-OSS, `--lora-scope all` adapts Q/K/V/O and the gate, up and down projections of every routed expert. Gate and up each share A across experts and learn a separate B per expert. Down learns a separate A per expert and shares B. The router, embeddings, output head and base weights stay frozen. Rank 64 trains 31,850,496 attention and 437,944,320 expert parameters. FP32 factors, gradients and both AdamW moments together take 7.00 GiB per replica. To reproduce the earlier 37.33% B300 result, set `--lora-scope qv --lora-rank 8` with one B300, 32K packing and decoder checkpointing off. [Tinker expert sharing](https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/hyperparam_utils/get_lora_param_count/) · [Thinking Machines layer ablation](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied)

| Expert configuration | Execution on CUDA |
| --- | --- |
| `--expert-weights mxfp4 --experts fused` | Keeps the checkpoint blocks and scales resident. Temporarily decodes one projection to BF16 for a native grouped matrix multiply, then releases it. Fuses the gate bias and SwiGLU, and fuses output bias, route weighting and reduction. Backward decodes again for the input gradient. |
| `--expert-weights mxfp4 --experts fused-tiles` | Decodes tiles inside grouped Triton kernels for forward and input gradients. Uses BF16 matrix multiplies and avoids a full temporary expert projection. |
| `--expert-weights mxfp4 --experts eager` | Packed correctness reference with temporary BF16 projections and eager pointwise operations. |
| `--expert-weights bf16` | Keeps expanded BF16 experts resident. Select eager experts for the historical baseline, or `--experts grouped` for frozen native grouped GEMMs. Full-weight training defaults to the eager path. |
| `--experts cute` | Uses the shared routed MoE layer for GPT-OSS on SM100/SM103. Base GEMMs and LoRA factors compute in BF16. Supports full training and optional LoRA. Pretrained weights expand to resident BF16. Install `.[cute-moe-cu13]` locally or use the standard Modal image. |

`--attention fa4` uses native per-head sinks and full or causal sliding-window attention on independent rows. `--attention flex` selects the Transformers FlexAttention implementation. `--checkpoint-layers` recomputes each decoder block during backward to reduce retained activations. [Attention provider](loom/kernels/fa4.py)

`--fuse-dense` fuses RMSNorm and rotary embedding operations with Inductor. `--head-backend fused --head-chunk-size 2048` computes each target log probability and its gradient with respect to the hidden state while the logits are available. Backward multiplies that stored gradient by the upstream loss weight. This moves output-head gradient work into the forward phase and bounds the workspace by the chunk size. The frozen head and fused expert paths both preserve FP32 adapter training.

## Package layout and configuration

| Package | What belongs here |
| --- | --- |
| [`loom.models`](loom/models/) | Architecture definitions, checkpoint loading and model factories. GPT-OSS and DeepSeek-V3 each own their model integration. |
| [`loom.layers`](loom/layers/) | Composable PyTorch modules with parameters, including attention, linear projections, LoRA factors and packed expert banks. |
| [`loom.kernels`](loom/kernels/) | Kernel launches and autograd wrappers for FA4, MXFP4 projections, expert dispatch and the output head. |

`Parallelism` describes the dense mesh with `dp × fsdp × cp` ranks. An EP group reuses ranks from that mesh, so `ep` must divide its world size. All counts default to one. The benchmark executes replicated DDP. Its `--dp` defaults to the torchrun world size, and it checks all four degrees before initializing a process group.

```python
from loom import DType, Parallelism
from loom.models import build_model
from loom.parameter_policy import configure_parameter_numerics

layout = Parallelism(dp=2)
assert Parallelism.from_dict(layout.to_dict()) == layout

rules = {"*.q_proj.lora_A.weight": {"forward": "fp32"}}
model = build_model("gpt-oss-tiny", dtype=DType.BF16, lora_rank=8,
                    numerics=rules, parallelism=layout)
policies = configure_parameter_numerics(model, parallelism=layout)
query_a = policies["model.layers.0.self_attn.q_proj.lora_A.weight"].to_dict()
```

Pass the same rules as a JSON file with `--numerics FILE` locally or on Modal. Keys are canonical parameter names or case-sensitive glob patterns. Each name may match one rule. A partial rule inherits the other fields, and setting `forward` alone requests the same operand dtype for backward. The report’s `numerics` object contains the resolved rules and can be saved as a new rules file for the same topology. Reapply the rules when constructing a model to resume a checkpoint. The two buffers of each packed expert projection are represented by one logical MXFP4 weight. Expert adapter keys use the same logical paths as adapter snapshots.

| `ParameterNumerics` field | Meaning |
| --- | --- |
| `storage`, `master` | Resident weight format and FP32 optimizer master. An FP32 trainable parameter can be its own master. Frozen weights and legacy full-training leaves updated directly in BF16/FP16 have a null master. |
| `forward`, `backward` | Weight operand formats. Bias-free `loom.layers.Linear` projections and individual dense or expert LoRA factors support FP32, FP16 and BF16 operands. LoRA leaf gradients remain FP32. |
| `gradient` | Accumulated parameter gradient dtype, or null for frozen weights. |
| `forward_all_gather`, `backward_all_to_all` | Wire formats for gathering weights and exchanging activation adjoints. |
| `gradient_reduce_scatter`, `gradient_all_reduce` | Wire formats for the corresponding parameter-gradient reductions. DDP uses the leaf gradient dtype for all-reduce. |

A null communication field means the collective is absent. `DType` serializes to `fp32`, `fp16`, `bf16`, `mxfp8`, `mxfp4` or `nvfp4`. Block-scaled formats describe values plus scales. The current packed GPT-OSS backend reads MXFP4 weights and uses BF16 operands. A model provider can declare fixed exceptions through `weight_operand_dtypes`, as DeepSeek-V3 does for its FP32 router. The config can describe future formats and layouts offline. An executable request for an unavailable kernel or collective raises an error. [Numerics schema](loom/numerics.py) · [Policy resolution](loom/parameter_policy.py) · [Parallelism](loom/parallelism.py)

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

The Miles callback supports text with one adapter at CP=1. Routing replay is a future integration. Independent padded rows pass through directly. For packed THD batches it pads documents into separate rows for one model call, then restores the packed order before handing full logits to Miles. This preserves document boundaries and position resets. A native packed-attention kernel and a chunk-aware Miles loss callback are future optimizations. Actor registration and sampler publication remain integration work. [Batch adapter](loom/miles.py)

Architecture authors can use the shared PyTorch layers or supply an independent implementation. To benchmark an importable model, pass `--model mypkg.decoder:build`. The factory takes keyword arguments `device` and `dtype` and returns an `nn.Module` exposing `vocab_size`. Its normal forward takes integer IDs shaped `[B,S]` and produces logits shaped `[B,S,V]`. Optional `lora_targets` lists linear layer names. A custom factory can also accept `weights="pretrained"`. Set `LOOM_MODEL_PACKAGE=mypkg` to include the local package in the Modal image. The runner can use a model directly without the benchmark factory. [Factory and optional model interface](loom/models/__init__.py) · [Shared layers](loom/layers/__init__.py) · [Native models](loom/models/tiny.py) · [HF reference provider](loom/models/transformers.py)

## Checkpoint names

Use the published architecture's Hugging Face parameter path for each logical base tensor. Preserve that path when adding LoRA or wrapping for DDP. For example, the GPT-OSS query projection uses the following keys.

| Tensor | Key | Shape |
| --- | --- | --- |
| Base weight, unwrapped PyTorch or canonical DCP model state | `model.layers.0.self_attn.q_proj.weight` | `[out, in]` |
| LoRA A, PEFT adapter file | `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` | `[rank, in]` |
| LoRA B, PEFT adapter file | `base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight` | `[out, rank]` |

The PEFT file prefix is `base_model.model.` followed by the complete architecture path. In memory and in the DCP model state, Loom attaches `lora_A.weight` and `lora_B.weight` directly to the projection. Ranks, adapter slot names, fused QKV slices and PEFT's runtime adapter name are absent from the portable keys. For packed GPT-OSS weights, the checkpoint stores the published `*_blocks` and `*_scales` names. The loader preserves those names and bytes. [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

- **Exchanging a linear-only adapter.** Install `.[adapters]` and call `loom.checkpoint.save_adapter(model, directory)` on one rank. A pretrained model supplies its base ID and revision. For custom weights, pass `base_model_name_or_path` and the corresponding revision. The directory contains `adapter_model.safetensors` and `adapter_config.json`. `load_adapter` validates the base identity, target names, rank, scaling and tensor shapes before applying weights. FP32 factors use unit scaling (`lora_alpha == r`). [Adapter I/O](loom/checkpoint.py)
- **Saving shared expert adapters.** With GPT-OSS `--lora-scope all`, `save_adapter` writes `loom_adapter_config.json` and `loom_adapter.safetensors` for loading in Loom. For example, `model.layers.0.mlp.experts.gate_proj.lora_A.weight` is a shared matrix shaped `[rank, hidden]`. The matching `lora_B.weight` is shaped `[experts, intermediate, rank]`. The manifest identifies the expert axis for each projection and factor. Serving this layout requires loader support or conversion.
- **Resuming Loom.** Pass `{"train": TrainingState(model, optimizer, step)}` to PyTorch DCP save/load on all ranks. It stores the base and adapter tensors, optimizer moments and update count under canonical parameter names. Data position and RNG state belong to the caller. Spindle's Miles-native resume directory requires its parametrization metadata and sharded adapter state. Megatron's `torch_dist` format likewise has its own sharded state dictionary and optimizer mappings. [Loom training state](loom/training_state.py) · [PyTorch DCP](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html) · [Megatron distributed checkpointing](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing) · [Spindle checkpoint reader](https://github.com/modal-labs/spindle/blob/798e4a2943476d11cb9198637977f2013a4af632/src/spindle/backends/miles_runtime/native_checkpoint.py#L14-L51)

For GPT-OSS Q/V, Spindle's sampler validator accepted a Loom adapter directory. Its pinned SGLang CPU loader read the prefixed PEFT keys and stacked Q, zero K and V slices exactly. This CPU check exercised file parsing and QKV packing with unused GPU runtime types stubbed. Live serving, expert adapters and other architectures still need end-to-end validation. Miles also has a sampler-specific export that omits the PEFT prefix. [Miles export mapping](https://github.com/modal-projects/miles/blob/e8142459617f8220825ddbacf054b8b17cabdd82/miles/backends/training_utils/checkpoint/adapter/key_mapping.py#L64-L74) · [SGLang QKV handling](https://github.com/modal-projects/sglang/blob/e003cf90c44c78249ce4ed3db3cf2f768af724a8/python/sglang/srt/lora/lora.py#L293-L336)

## Reading a benchmark

The canonical generator samples lengths approximately uniformly **by sequence count** from 512 through `--context-length` (default 32,768). It draws one integer per equal-width interval, shuffles the lengths using `--seed` (default 42), and stops before the next sequence would exceed the padded budget (default 2²⁰). To fill the requested lengths it tokenizes unsplit ShareGPT conversations with the pinned GPT-OSS chat template and a fixed date of 2025-08-05. Each row is a prefix of a different conversation. Every optimizer update replays that same batch. [Pinned ShareGPT source](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca/HTML_cleaned_raw_dataset) · [Pinned GPT-OSS tokenizer](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Generator](loom/prepare_data.py)

| Context cap | Conversations | Observed lengths | Real inputs | Padding | Next-token targets |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 240 | 514–8,165 | 1,041,815 | 6,761 | 1,041,575 |
| 32,768 | 62 | 557–32,444 | 1,047,068 | 1,508 | 1,047,006 |

The ragged NumPy archive stores int32 token IDs and int64 row offsets. Its JSON manifest records the corpus and tokenizer revisions, selected source rows, length policy and SHA-256. Loom passes each conversation through the model independently in the single-row recipe. It physically right-pads rows up to the global slot budget, masks pad targets, and excludes padding from useful FLOPs and token throughput. Each row predicts every real token after its first, including user text, assistant text and chat formatting. A run with `--microbatch-size 1` and the 32K cap accumulates 62 forward/backward passes before one AdamW update. The runner reads the context cap and padded budget from the manifest. An explicit `--padded-batch-tokens` overrides the budget.

For fixed-length controls, `--token-file` also accepts an int32 `.npy` matrix shaped `[sequences, seq_len]`. The separate `--global-batch-tokens` option sets an exact **real-input** budget. Use the target model's tokenizer for custom rows. Data-parallel ranks read disjoint row ranges and must execute the same number of backward calls. When each uncombined row takes one backward call, the number of ranks must divide the number of rows.

With FA4, `--pack-tokens 32768` coalesces consecutive whole rows within this physical microbatch budget. For the 32K fixture it reduces accumulation from 62 to 41 calls on one GPU. Positions restart at each chat, cumulative offsets isolate attention, and the loss mask excludes cross-chat targets. The real-token, padding and useful-FLOP counts stay fixed.

Attention backend choice can affect expert selection in BF16. On a 513-token tiny GPT-OSS parity case on H200, FlexAttention changed three token/layer routing decisions relative to eager attention. The 99th percentile absolute change in next-token log probability was 0.00294. The largest change was 0.0828 with live routing and 0.00297 when the diagnostic replayed the eager expert indices.

Omitting `--token-file` uses seeded synthetic IDs for smoke tests and shape experiments. `--seq-len 256,128` uses two native-length microbatches. Adding `--pad-to-longest` keeps the examples and targets fixed while sending extra rows through attention and the experts. Both data modes divide the summed loss by the selected next-token count across the update and all replicas. `--routing` collects expert row counts per layer and rank in a separate pass after timing.

The JSON includes individual steps, mean forward/backward/optimizer times, total wall time, real and padded input counts, target tokens, throughput, and per-rank peak PyTorch allocated and reserved bytes. CUDA events measure phases. Wall time covers target normalization, clearing gradients, accumulation, gradient norm and the update. Model construction, input preparation, result gathering and routing diagnostics are outside that interval. Across ranks each step uses the slowest elapsed time for the reported phase. Throughput divides global real inputs or selected targets by wall time and GPU count. With `--head-chunk-size N`, the benchmark computes target log probabilities in chunks and replays the head projection in backward. Full training in BF16 uses AdamW states in parameter dtype. LoRA uses FP32 parameters, gradients and AdamW states with GEMMs in activation dtype.

## Model FLOPs utilization

Loom reports **whole-step MFU** and **forward-plus-backward MFU** as percentages. They share a numerator. The former uses mean wall time per optimizer update. The latter uses the mean slowest-rank forward-plus-backward time. Each rank supplies its real sequence lengths and observed device name.

```text
useful FLOPs per update = sum over ranks of (forward + activation-gradient + weight-gradient FLOPs)
MFU (%) = 100 × useful FLOPs per update / (mean elapsed seconds × sum of per-GPU dense peak FLOP/s)
```

The `useful_matmul_v1` convention counts two FLOPs per multiply-add, top-k expert assignments, shared experts, router projections and causally visible QK/PV pairs (including sliding windows). Each block processes S real input rows per sequence. The head receives credit for S−1 next-token predictions. LoRA includes adapter gradients and the frozen base projections needed to propagate them. Padding, rematerialization and optimizer arithmetic get no numerator credit. Their elapsed time stays in the corresponding denominator. Elementwise operations and embeddings are outside the estimate. This is an architecture-specific estimate of useful model work; CUPTI traces measure executed kernels. [FLOP formulas](loom/flops.py) · [Independent matmul-counter checks](tests/test_mfu_oracle.py) · [PaLM, Appendix B](https://arxiv.org/abs/2204.02311)

The JSON records integer counts, the aggregate peak and achieved TFLOP/s. Each rank records its peak source and derivation. All MFUs use a dense BF16-equivalent denominator, including runs with MXFP4 expert weights. Nominal dense BF16 peaks per GPU are 312 TFLOP/s for A100 (40/80 GB PCIe or SXM4), 362.05 for L40S, 989.5 for H200 SXM, 2,250 for B200 and B300 SXM, and 2,500 for GB200 and GB300. A run uses its reported hardware name. Unknown GPU types produce a null MFU unless you supply the dense BF16 peak via `--peak-tflops`. CPU reports use null MFU percentages. Custom providers can implement `estimate_flops(sequence_lengths) -> FlopCount`. The denominator uses nominal peak even if clocks are power-limited. [Peak resolver](loom/hardware.py) · [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) · [HGX B300](https://www.nvidia.com/en-us/data-center/hgx/) · [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)

## Perfetto traces

`--trace-dir` captures one **additional optimizer update** after the measured steps. The launcher returns one compressed Chrome trace per rank to that local directory. Open `rank-0000.json.gz` with **Open trace file** in [Perfetto](https://ui.perfetto.dev/).

```bash
LOOM_GPU=H200 modal run modal_bench.py --model gpt-oss-20b --weights pretrained \
    --microbatches 2 --seq-len 256,128 --trace-dir traces/gpt-oss --trace-activities cuda

LOOM_GPU=B300 modal run modal_bench.py --model tiny-moe \
    --trace-dir traces/tiny-moe --trace-activities cpu,cuda --trace-stacks
```

On a GPU the default is CPU and CUDA. CUDA-only traces show the kernel timeline and runtime correlations. CPU activity adds `loom.forward`, `loom.backward` and `loom.optimizer` ranges. `--trace-stacks` adds host call sites to CPU events, which can be followed to their CUDA kernels. Use `--trace-activities cpu` for CPU-only traces. The local `python -m loom.bench` command accepts the same flags.

For a long training step use `--trace-mode phases` to record CPU and CUDA stream intervals for every microbatch and the optimizer. The spans contain sequence lengths and real and padded counts. For individual operator and kernel details use the default `--trace-mode operators`. With CPU and CUDA enabled, search for `loom.lora.` to locate the attention factors and expert adapter operations on the timeline. A focused replay with `--microbatches 1 --microbatch-size 1` uses the first row of the same corpus.

## ShareGPT benchmarks on Modal

Reports and Perfetto traces are generated locally. Pass an output path under the Git-ignored `benchmarks/` directory to retain a run.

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

Every row below uses rank-8 Q/V LoRA and replays the same 62 conversations, 1,048,576 physical slots and 21.932 PFLOPs of useful model work per optimizer update. Each timing is the mean of two complete updates after one warmup. At the B300 dense BF16 peak of 2.25 PFLOP/s, 30% MFU requires a step time of 32.492 s or less.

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

The largest actual packs in the single-B300 runs were 32,450 and 64,393 token slots. Peak PyTorch allocation rose from 91.48 to 168.23 GiB, or **2.46 MiB per additional concurrent token**. This two-point estimate includes saved activations and temporary workspace for the uncheckpointed execution path. The corresponding allocator reservation peaks were 128.60 and 173.78 GiB. For scale, one BF16 output of width 2,880 saved for each of four routed experts in 24 layers costs 540 KiB per token on its own. [Expert reduction](loom/kernels/mxfp4_moe.py)

The two-B300 replicated DDP runs used the same rank-8 Q/V adapters and fixed global update. With a 65,536-token cap per GPU, each rank ran 11 forward/backward passes. The update took 14.62 s at 33.34% whole-step BF16-equivalent MFU, with peak allocation of 167.92 and 159.40 GiB on the two ranks. At 131,072 tokens per GPU, checkpointing every decoder block reduced the peaks to 46.20 and 49.74 GiB. Each rank ran five passes, and the update took 19.71 s at 24.73% MFU.

### Rank-64 attention and expert LoRA on two B300s

Both runs trained all seven projections on the same 62 conversations. Each AdamW update consumed 1,047,068 real tokens in 1,048,576 physical slots. MFU uses 22.620 PFLOPs of useful work per update and a dense BF16 peak of 4.50 PFLOP/s across the two GPUs. The table gives the mean of two timed updates after one warmup. Layer checkpointing uses additional forward computation during backward.

| Token cap per GPU | Decoder checkpointing | Passes per GPU | Step s | Real inputs/s across both GPUs | Whole-step MFU | Peak allocated GiB per rank |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 65,536 | Off | 11 | 16.35 | 64,022 | **30.73%** | 227.86 / 216.52 |
| 131,072 | All 24 layers | 5 | 22.94 | 45,648 | **21.91%** | 69.79 / 74.91 |

At the 65,536 cap, two replicas together can process up to 131,072 token slots per forward/backward pass. At the 131,072 cap, rank 1's largest individual pack contained 131,058 slots. In both runs the longest conversation was 32,444 tokens, with attention isolated at each conversation boundary.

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

Loom starts at PP=1. Small, variable RL batches can have too few microbatches to fill a pipeline. Lequn Chen's Lotus design separates a dense mesh (replicated DP, FSDP, CP) from an expert mesh (expert FSDP, EP). It keeps expert dispatch inside a fast interconnect domain, shards expert weights across domains, and gathers KV for long-context attention. Loom currently executes replicated DP. PP, TP, EP, FSDP and CP each have degree one. The eager MoE paths use local expert operations. The JSON reports the actual parallel degrees. [Chen's Lotus talk, slides 7–18 and 22–23](https://le.qun.ch/en/blog/2026/12/10/lotus-2611-agentsys/)

The next large-model milestones are a reduced DeepSeek-V4.1-Flash causal encoder/decoder with compressed sparse attention and a reduced Kimi-K3.1-Pro with KDA and gated sparse attention. Compare each against its reference on masked token scores, gradients and an update before scaling it. The full checkpoints need sharded model state and architecture-specific kernels. A captured rollout with the production routing distribution is the next workload for choosing between work on packing, grouped expert GEMMs, EP dispatch and recomputation. [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

Run the CPU tests with `python -m pip install -e '.[test,data,models,pretrained,adapters]' peft==0.18.0` and `OMP_NUM_THREADS=1 python -m pytest -q`. The suite covers corpus window selection, real-token loading and sharding, masked microbatch and DDP update parity, Miles callback semantics, packed boundaries, checkpoint names, DCP resume and exchange with PEFT.
