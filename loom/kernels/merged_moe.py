"""Experimental frozen-base MoE: merge BF16 adapter weights for the forward and dX.

Factor gradients contract through rank-sized projections of the upstream
gradient and the input. This avoids materializing a full expert-weight gradient.
"""

import torch
import torch.nn.functional as F

from .cute_moe import _config, _InterleaveFactors, _project, _values
from .moe_activation import gated_activation


def _matmul(x, w, cu, config):
    if isinstance(w, torch.Tensor):
        return _project(x, w, cu, config)
    from .blockscaled_moe import _project as blockscaled_project

    return blockscaled_project(x, cu, w)


def _factor_grads(x, grad, cu, a, b, need_a, need_b):
    from quack.gemm_interface import gemm

    da = db = None
    if a.ndim == 2:
        if need_a:
            dr = gemm(grad, b, cu_seqlens_m=cu, tuned=False)
            da = dr.T @ x
        if need_b:
            reduced = x @ a.T
            db = gemm(grad.T, reduced, cu_seqlens_k=cu, tuned=False)
    else:
        if need_a:
            dr = grad @ b
            da = gemm(dr.T, x, cu_seqlens_k=cu, tuned=False)
        if need_b:
            reduced = gemm(x, a.mT, cu_seqlens_m=cu, tuned=False)
            db = grad.T @ reduced
    return da, db


class _MergedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cu, a, b, forward, adjoint, config):
        ctx.config, ctx.adjoint = config, adjoint
        ctx.save_for_backward(x, cu, a, b)
        return _matmul(x, forward, cu, config)

    @staticmethod
    def backward(ctx, grad):
        x, cu, a, b = ctx.saved_tensors
        grad = grad.contiguous()
        dx = (
            _matmul(grad, ctx.adjoint, cu, ctx.config)
            if ctx.needs_input_grad[0]
            else None
        )
        da, db = _factor_grads(x, grad, cu, a, b, *ctx.needs_input_grad[2:4])
        return dx, None, da, db, None, None, None


class _MergedBF16(torch.autograd.Function):
    """Fuse gating with W13 forward and its adjoint with the W2 input gradient."""

    @staticmethod
    def forward(ctx, x, cu, a, b, da, db, w13, w2, config, activation):
        from .cute_moe_epilogues import expert_epilogues

        gate, _, dgate, _ = expert_epilogues(activation)
        ctx.config, ctx.dgate = config, dgate
        result = gate(x, w13.mT, cu_seqlens_m=cu, config=config, tuned=False)
        act, pre = result["activated"], result["D"]
        need = ctx.needs_input_grad
        ctx.save_for_backward(
            cu,
            a,
            b,
            da,
            db,
            w13,
            w2,
            x if any(need[2:4]) else None,
            act if any(need[4:6]) else None,
            pre if need[0] or any(need[2:4]) else None,
        )
        return _project(act, w2.mT, cu, config)

    @staticmethod
    def backward(ctx, dy):
        cu, a, b, da, db, w13, w2, x, act, pre = ctx.saved_tensors
        need = ctx.needs_input_grad
        dy = dy.contiguous()
        dx = dga = dgb = dda = ddb = None
        if pre is not None:
            dpre = ctx.dgate(
                dy, w2, pre, cu_seqlens_m=cu, config=ctx.config, tuned=False
            )["D"]
            if need[0]:
                dx = _project(dpre, w13, cu, ctx.config)
            if x is not None:
                dga, dgb = _factor_grads(x, dpre, cu, a, b, *need[2:4])
        if act is not None:
            dda, ddb = _factor_grads(act, dy, cu, da, db, *need[4:6])
        return dx, None, dga, dgb, dda, ddb, None, None, None, None


@torch.no_grad()
def _prepare_bank(bank, a, b, precision):
    base = _values(bank)
    if a.ndim == 2:
        weight = torch.addmm(base.flatten(0, 1), b.flatten(0, 1), a).view_as(base)
    else:
        weight = torch.baddbmm(base, b.expand(base.size(0), -1, -1), a)
    if precision == "bf16":
        return weight.mT, weight
    from .mxfp8_training import _operand, _weight_parts

    if weight.size(1) % 32 or weight.size(2) % 32:
        raise ValueError("merged MXFP8 expert widths must be divisible by 32")
    q, sf, qt, st = _weight_parts(weight, adjoint=True, tiled=False)
    return _operand(q.mT, sf, -2), _operand(qt.mT, st, -2)


def prepare_merged(gate_up, down, *, factors, precision, stream):
    """Prepare both projection directions once for this forward/backward graph.

    Pass the returned function as local_mlp to one or more routed_moe calls.
    Prepare fresh weights after every adapter update. Pass lora=None to each
    route, then reduce_shared_lora_grads(factors, group) after accumulation.
    The forward and dX use BF16 effective weights or independent rowwise MXFP8
    encodings for each orientation. Factor gradients use the BF16 inputs and
    output gradients with a straight-through derivative of the weight cast.
    """
    if any(isinstance(w, torch.Tensor) and w.requires_grad for w in (gate_up, down)):
        raise ValueError("merged forward trains adapter factors on frozen base weights")
    if precision not in ("bf16", "mxfp8") or factors is None:
        raise ValueError("expected BF16 or MXFP8 math and six LoRA factors")
    ga, gb, ua, ub, da, db = factors
    device = ga.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 10:
        raise ValueError("merged CuTe expert projections require a Blackwell GPU")
    if stream.device != device or any(
        v.device != device for v in (*factors, gate_up, down)
    ):
        raise ValueError(
            "weights, factors and the preparation stream must share a device"
        )
    e, h, i = down.shape
    r = ga.size(0)
    expected = [(r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r)]
    if gate_up.shape != (e, 2 * i, h) or [tuple(v.shape) for v in factors] != expected:
        raise ValueError(
            "expected interleaved gate/up, down and six shared-outer LoRA factors"
        )
    owner = torch.cuda.current_stream(device)
    stream.wait_stream(owner)
    with torch.cuda.stream(stream):
        for factor in factors:
            factor.record_stream(stream)
        for bank in (gate_up, down):
            tensors = (
                (bank,)
                if isinstance(bank, torch.Tensor)
                else (bank.values, bank.block_scales, bank.expert_scales)
            )
            for value in tensors:
                if value is not None:
                    value.record_stream(stream)
        a = torch.cat((ga, ua)).to(torch.bfloat16)
        b = _InterleaveFactors.apply(gb, ub, torch.bfloat16)
        da, db = da.to(torch.bfloat16), db.to(torch.bfloat16)
        w13 = _prepare_bank(gate_up, a, b, precision)
        w2 = _prepare_bank(down, da, db, precision)
        ready = stream.record_event()
    config = _config(device, 256, 256, 2, 1)

    def local(
        rows, ends, _gate_up, _down, *, lora=None, shared_reduced=None, activation
    ):
        if lora is not None or shared_reduced is not None:
            raise ValueError(
                "merged adapters expect routed rows without separate shared projections"
            )
        if rows.device != device or rows.dtype != torch.bfloat16 or rows.size(1) != h:
            raise ValueError(
                "expected BF16 rows of the prepared hidden width on the same GPU"
            )
        current = torch.cuda.current_stream(device)
        current.wait_event(ready)
        for operand in (a, b, da, db, *w13, *w2):
            if isinstance(operand, torch.Tensor):
                operand.record_stream(current)
            else:
                operand.qdata.record_stream(current)
                operand.scale.record_stream(current)
        if not rows.size(0):
            for factor in (a, b, da, db):
                rows = rows + factor.reshape(-1)[:0].sum().to(rows.dtype)
            return rows
        cu = F.pad(ends, (1, 0))
        if precision == "bf16":
            return _MergedBF16.apply(
                rows, cu, a, b, da, db, w13[1], w2[1], config, activation
            )
        pre = _MergedLinear.apply(rows, cu, a, b, *w13, config)
        act = gated_activation(pre, activation=activation)
        return _MergedLinear.apply(act, cu, da, db, *w2, config)

    return local
