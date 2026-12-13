"""CuTeDSL epilogues for routed gate/up activations and their adjoints.

The GEMM mainloop is provided by QuACK. Forward runs on adjacent gate/up
accumulators of W13. Backward runs on W2's input-gradient accumulator and
reads the saved, interleaved W13 preactivation in that same launch.
"""

from functools import lru_cache

import cutlass.cute as cute
from cutlass import BFloat16, Float32
from cutlass.cute import TensorSSA
from quack.activation import dswiglu, dswiglu_oai, sigmoid, swiglu, swiglu_oai, tanh
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.epilogue.math import Pair, pack, unpack
from quack.epilogue.ops import TileLoad

Lane = Float32 | TensorSSA


def _bf16(x: Lane) -> Lane:
    return x.to(BFloat16).to(Float32)


def _softcap(gate: Lane, up: Lane) -> Lane:
    capped_gate = 4.0 * tanh(gate * 0.25)
    capped_up = 25.0 * tanh(up * 0.04)
    return capped_gate * sigmoid(gate) * capped_up


def _softcap_adjoint(gate: Lane, up: Lane, grad: Lane) -> Pair:
    g = tanh(gate * 0.25)
    u = tanh(up * 0.04)
    s = sigmoid(gate)
    # The sigmoid consumes the raw preactivation, not its capped value.
    dgate = (1.0 - g * g) * s + (4.0 * g) * s * (1.0 - s)
    return pack(grad * dgate * (25.0 * u), grad * (4.0 * g) * s * (1.0 - u * u))


def _swiglu_adjoint(gate: Lane, up: Lane, grad: Lane) -> Pair:
    dgate, dup, _ = dswiglu(gate, up, grad)
    return pack(dgate, dup)


def _clipped_swiglu(gate: Lane, up: Lane) -> Lane:
    return swiglu_oai(gate, up, alpha=1.702, limit=7.0)


@cute.jit
def _clipped_swiglu_adjoint(gate: Float32, up: Float32, grad: Float32) -> Pair:
    # Match Loom's torch.clamp derivative, including both endpoints.
    g = Float32(7.0) if gate > 7.0 else gate
    u = Float32(7.0) if up > 7.0 else up
    u = Float32(-7.0) if u < -7.0 else u
    dgate, dup, _ = dswiglu_oai(g, u, grad, alpha=1.702)
    return pack(
        dgate if gate <= 7.0 else Float32(0.0),
        dup if abs(up) <= 7.0 else Float32(0.0),
    )


@lru_cache(maxsize=3)
def expert_epilogues(activation: str) -> tuple[EpiMod, EpiMod, EpiMod, EpiMod]:
    """Specialize all four GEMM epilogues once per gating function."""
    from ...layers.moe_config import MoEActivation

    activate, adjoint = {
        "swiglu": (swiglu, _swiglu_adjoint),
        "clipped_swiglu": (_clipped_swiglu, _clipped_swiglu_adjoint),
        "softcapped_swiglu": (_softcap, _softcap_adjoint),
    }[MoEActivation(activation).value]

    @gemm_epilogue(outputs=("activated",), mode="acc_pair")
    def gate_up_act(acc: Pair) -> dict[str, Pair | Lane]:
        gate, up = unpack(acc)
        gate, up = _bf16(gate), _bf16(up)
        return {"D": pack(gate, up), "activated": activate(gate, up)}

    @gemm_epilogue(outputs=("activated",), mode="acc_pair")
    def gate_up_lora_act(acc: Pair, c: Pair) -> dict[str, Pair | Lane]:
        gate, up = unpack(acc)
        gate_delta, up_delta = unpack(c)
        # Preserve each BF16 projection and residual addition boundary.
        gate = _bf16(_bf16(gate) + gate_delta)
        up = _bf16(_bf16(up) + up_delta)
        return {"D": pack(gate, up), "activated": activate(gate, up)}

    @gemm_epilogue(mode="packed_cd_b16x2")
    def down_dgrad_act(acc: Lane, c: Pair) -> dict[str, Pair | Lane]:
        gate, up = unpack(c)
        return {"D": adjoint(gate, up, _bf16(acc))}

    @gemm_epilogue(mode="packed_cd_b16x2", ops={"delta": TileLoad("delta")})
    def down_lora_dgrad_act(acc: Lane, c: Pair, delta: Lane) -> dict[str, Pair | Lane]:
        gate, up = unpack(c)
        return {"D": adjoint(gate, up, _bf16(_bf16(acc) + delta))}

    return gate_up_act, gate_up_lora_act, down_dgrad_act, down_lora_dgrad_act
