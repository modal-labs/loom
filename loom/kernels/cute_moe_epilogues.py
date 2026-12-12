"""CuTeDSL epilogues for routed gate/up activations and their adjoints.

The GEMM mainloop is provided by QuACK. Forward runs on adjacent gate/up
accumulators of W13. Backward runs on W2's input-gradient accumulator and
reads the saved, interleaved W13 preactivation in that same launch.
"""

from functools import lru_cache

from cutlass import BFloat16, Float32
from quack.activation import dswiglu, dswiglu_oai, sigmoid, swiglu, swiglu_oai, tanh
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import pack, unpack
from quack.epilogue.ops import TileLoad


def _bf16(x):
    return x.to(BFloat16).to(Float32)


def _softcap(gate, up):
    capped_gate = 4.0 * tanh(gate * 0.25)
    capped_up = 25.0 * tanh(up * 0.04)
    return capped_gate * sigmoid(gate) * capped_up


def _softcap_adjoint(gate, up, grad):
    g = tanh(gate * 0.25)
    u = tanh(up * 0.04)
    s = sigmoid(gate)
    # The sigmoid consumes the raw preactivation, not its capped value.
    dgate = (1.0 - g * g) * s + (4.0 * g) * s * (1.0 - s)
    return pack(grad * dgate * (25.0 * u), grad * (4.0 * g) * s * (1.0 - u * u))


def _swiglu_adjoint(gate, up, grad):
    dgate, dup, _ = dswiglu(gate, up, grad)
    return pack(dgate, dup)


def _gpt_oss(gate, up):
    return swiglu_oai(gate, up, alpha=1.702, limit=7.0)


def _gpt_oss_adjoint(gate, up, grad):
    dgate, dup, _ = dswiglu_oai(gate, up, grad, alpha=1.702, limit=7.0)
    return pack(dgate, dup)


@lru_cache(maxsize=3)
def expert_epilogues(activation):
    """Specialize all four GEMM epilogues once per gating function."""
    activate, adjoint = {
        "swiglu": (swiglu, _swiglu_adjoint),
        "gpt_oss": (_gpt_oss, _gpt_oss_adjoint),
        "softcapped_swiglu": (_softcap, _softcap_adjoint),
    }[activation]

    @gemm_epilogue(outputs=("activated",), mode="acc_pair")
    def gate_up_act(acc):
        gate, up = unpack(acc)
        gate, up = _bf16(gate), _bf16(up)
        return {"D": pack(gate, up), "activated": activate(gate, up)}

    @gemm_epilogue(outputs=("activated",), mode="acc_pair")
    def gate_up_lora_act(acc, c):
        gate, up = unpack(acc)
        gate_delta, up_delta = unpack(c)
        # Preserve each BF16 projection and residual addition boundary.
        gate = _bf16(_bf16(gate) + gate_delta)
        up = _bf16(_bf16(up) + up_delta)
        return {"D": pack(gate, up), "activated": activate(gate, up)}

    @gemm_epilogue(mode="packed_cd_b16x2")
    def down_dgrad_act(acc, c):
        gate, up = unpack(c)
        return {"D": adjoint(gate, up, _bf16(acc))}

    @gemm_epilogue(mode="packed_cd_b16x2", ops={"delta": TileLoad("delta")})
    def down_lora_dgrad_act(acc, c, delta):
        gate, up = unpack(c)
        return {"D": adjoint(gate, up, _bf16(_bf16(acc) + delta))}

    return gate_up_act, gate_up_lora_act, down_dgrad_act, down_lora_dgrad_act
