# Kernels

Look up a kernel by the operation it implements. The [layers](../layers/) and
[models](../models/) own parameters and select implementations. Tests live
beside the kernels they exercise.

| Operation | Start here |
| --- | --- |
| Causal attention | [FA4](attention/fa4.py) and [context-parallel attention](attention/cp/causal.py) |
| Context parallelism | [Document layouts](attention/cp/layout.py), [KV gathers](attention/cp/gather.py) and [boundary exchanges](attention/cp/exchange.py) |
| Recurrent attention | [Scan dispatch and state handoff](attention/recurrent/scan.py) for [GDN](attention/recurrent/gdn.py), [GDP](attention/recurrent/gdp.py) and [KDA](attention/recurrent/kda.py) |
| Other attention variants | [Sparse MLA and MQA](attention/sparse/), [Qwen sparse attention](attention/qsa/) and [relative position bias](attention/relative/) |
| Residual connections | [Attention residuals](residual/attention.py), [mHC](residual/mhc.py), [hyper-connections](residual/hyper_connection.py), [three-stream mixing](residual/three_stream.py) and [recurrent gates](residual/recurrent_gate.py) |
| Feed-forward layers | [Activations and replay](activation/), [dense and grouped projections](linear/) and [low-precision conversions](quantization/) |
| Local experts | [CuTe](moe/cute_mlp.py) and [PyTorch](moe/torch_mlp.py) implementations, [routing and reductions](moe/routing/) and [expert weights](moe/weights/) |
| Expert parallelism | [Placement](moe/peer/placement.py), [NVLink transfers](moe/peer/nvlink.py) and the [peer execution plan](moe/peer/native.py) |
| Vocabulary | [Host embeddings](host_embedding.py), [output projection](head.py) and [selected log probabilities](logprobs.py) |

Keep package initializers lightweight. Import hardware-specific backends at
the point of use so CPU tools can load configurations and layouts independently.
