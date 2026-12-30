import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
from mamba_ssm.ops.triton.mamba3.mamba3_siso_fwd import _siso_vjp, mamba3_siso_fwd


def rotate(x, bias, phi):
    u = x.repeat_interleave(phi.shape[1] // x.shape[1], 1) + bias
    re, im = u[..., ::2], u[..., 1::2]
    return torch.stack((re * phi.cos() - im * phi.sin(), re * phi.sin() + im * phi.cos()), -1).flatten(-2)


def attention(inputs, boundaries, raw):
    """Quadratic FP64 attention oracle. No chunk partition or state history."""
    Q, K, V, ADT, DT, Trap, qb, kb, angle, D, Z, ssm, k0, v0, *extra = inputs
    outputs, angles, states, keys, values = [], [], [], [], []
    for seq, (begin, end) in enumerate(itertools.pairwise(boundaries)):
        sl = slice(begin, end)
        v, a, dt, trap = V[0, sl], ADT[0, :, sl], DT[0, :, sl], Trap[0, :, sl].sigmoid()
        theta = angle[0, sl]
        if not raw:
            theta = (theta.tanh() * math.pi * dt.T.unsqueeze(-1)).cumsum(0) + extra[0][seq]
            theta = torch.remainder(theta, 2 * math.pi)
            angles.append(theta[-1])
        phi = F.pad(theta, (0, Q.shape[-1] // 2 - theta.shape[-1]))

        q, k = rotate(Q[0, sl], qb, phi), rotate(K[0, sl], kb, phi)
        start = (
            ssm[seq]
            + v0[seq, :, :, None] * k0[seq, :, None, :] * (dt[:, 0] * (1 - trap[:, 0]))[:, None, None]
        )
        fwd = F.pad((dt * (1 - trap))[:, 1:], (0, 1))
        scaled = k * (dt * trap + fwd).T.unsqueeze(-1)
        prefix = a.cumsum(-1)
        mask = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).exp().tril()
        scores = torch.einsum("thn,shn->hts", q, scaled) * mask
        y = torch.einsum("hts,shp->thp", scores, v)
        y = y + torch.einsum("ht,thn,hpn->thp", prefix.exp(), q, start)
        y = y + (D - (q * k).sum(-1) * fwd.T).unsqueeze(-1) * v
        outputs.append(y if Z is None else y * F.silu(Z[0, sl]))
        states.append(
            start * prefix[:, -1, None, None].exp()
            + torch.einsum("ht,thp,thn->hpn", (prefix[:, -1:] - prefix).exp(), v, scaled)
        )
        keys.append(k[-1])
        values.append(v[-1])
    terminal = [torch.stack(t) for t in (states, keys, values)]
    if not raw:
        terminal.insert(0, torch.stack(angles))
    return (torch.cat(outputs).unsqueeze(0), *terminal)


@pytest.mark.parametrize("raw,packed", [(True, False), (True, True), (False, False), (False, True)])
def test_siso_vjp(raw, packed, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    torch.manual_seed(59)
    t, h, g, n, p, c = 67, 4, 2, 32, 32, 32
    bounds = [0, 19, t] if packed else [0, t]
    cu = torch.tensor(bounds, dtype=torch.int32, device="cuda") if packed else None
    count = len(bounds) - 1
    dtype = torch.float32 if raw else torch.bfloat16

    def rand(*shape, factor=1.0, typ=dtype):
        return (torch.randn(shape, device="cuda") * factor).to(typ)

    inputs = [
        rand(1, t, g, n, factor=0.3),
        rand(1, t, g, n, factor=0.3),
        rand(1, t, h, p, factor=0.5),
        -0.01 - 0.05 * torch.rand(1, h, t, device="cuda"),
        0.02 + 0.04 * torch.rand(1, h, t, device="cuda"),
        rand(1, h, t),
        rand(h, n, factor=0.05, typ=torch.float32),
        rand(h, n, factor=0.05, typ=torch.float32),
        rand(1, t, h, n // 4, factor=0.1),
        rand(h, factor=0.25, typ=torch.float32),
        rand(1, t, h, p),
        rand(count, h, p, n, factor=0.025, typ=torch.float32),
        rand(count, h, n, factor=0.3, typ=torch.float32),
        rand(count, h, p, factor=0.5, typ=torch.float32),
    ]
    if not raw:
        inputs.append(0.4 + torch.rand(count, h, n // 4, device="cuda") * 0.2)
        for v in inputs:
            v.requires_grad_()
    frozen = [v.clone() for v in inputs]
    leaves = [v.detach().double().requires_grad_() for v in inputs]
    expected = attention(leaves, bounds, raw)
    if raw:
        args = (*inputs[:11], tuple(inputs[11:]))
        out, *_, terminal = mamba3_siso_fwd(*args, chunk_size=c, return_final_states=True, cu_seqlens=cu)
        ys = (out, *terminal)
    else:
        ys = mamba3_siso_combined(
            *inputs[:11], (inputs[-1], *inputs[11:14]), chunk_size=c, return_final_states=True, cu_seqlens=cu
        )

    def check(actual, ref):
        err = (actual.double() - ref).abs()
        l2, peak = (1.0e-5, 3.0e-5) if raw else (0.015, 0.04)
        assert err.norm() <= l2 * ref.norm()
        assert err.max() <= peak * ref.abs().max()

    for actual, ref in zip(ys, expected, strict=True):
        check(actual, ref)
    indices = tuple(range(len(ys)))
    for live in (indices, indices[1:], *((i,) for i in indices), ()):
        seeds = tuple(torch.randn_like(v) if i in live else torch.zeros_like(v) for i, v in enumerate(ys))
        saved = [v.clone() for v in seeds]
        want = torch.autograd.grad(expected, leaves, [g.double() for g in seeds], retain_graph=True)
        if raw:
            grads = _siso_vjp(*args, dout=seeds[0], chunk_size=c, final_seeds=seeds[1:], cu_seqlens=cu)
        elif len(live) == 1:
            # Check materialization of the unused state and output seeds.
            i = live[0]
            grads = torch.autograd.grad(ys[i], inputs, seeds[i], retain_graph=True)
        else:
            grads = torch.autograd.grad(ys, inputs, seeds, retain_graph=True)
        for actual, ref in zip(grads, want, strict=True):
            check(actual, ref)
        for actual, orig in zip((*inputs, *seeds), (*frozen, *saved), strict=True):
            assert torch.equal(actual, orig)


@pytest.mark.parametrize(
    "skip,states", [(False, "none"), (True, "none"), (False, "terminal"), (True, "initial"), (True, "double")]
)
def test_siso_optional_states(skip, states):
    """Partial chunks and heads with independent initial and terminal state flags."""
    torch.manual_seed(83)
    t, h, n, p = 19, 2, 24, 24

    def rand(*shape):
        return (torch.randn(*shape, device="cuda") * 0.25).bfloat16()

    inputs = {
        "Q": rand(1, t, 1, n),
        "K": rand(1, t, 1, n),
        "V": rand(1, t, h, p),
        "ADT": -0.01 - 0.05 * torch.rand(1, h, t, device="cuda"),
        "DT": 0.02 + 0.04 * torch.rand(1, h, t, device="cuda"),
        "Trap": rand(1, h, t),
        "Q_bias": rand(h, n).float(),
        "K_bias": rand(h, n).float(),
        "Angles": rand(1, t, h, n // 4).abs(),
    }
    if skip:
        inputs["D"] = rand(h).float()
    else:
        inputs["Z"] = rand(1, t, h, p)
    initial = ()
    if states == "double":
        for name in ("Q_bias", "K_bias", "D"):
            inputs[name] = inputs[name].double()
    elif states != "none":
        # The model and the upstream test can use BF16 projection biases.
        inputs["Q_bias"] = inputs["Q_bias"].bfloat16()
        inputs["K_bias"] = inputs["K_bias"].bfloat16()
    if states == "initial":
        initial = (
            rand(1, h, n // 4).float().abs() + 0.3,
            rand(1, h, p, n).float(),
            rand(1, h, n).float(),
            rand(1, h, p),
        )
    values = tuple(x.requires_grad_() for x in (*inputs.values(), *initial))
    old = [x.clone() for x in values]
    leaves = [v.detach().double().requires_grad_() for v in values]

    def zero(*shape):
        return leaves[0].new_zeros(1, h, *shape)

    angle, ssm, key, value = (
        leaves[10:]
        if initial
        else (
            zero(n // 4),
            zero(p, n),
            zero(n),
            zero(p),
        )
    )
    ref_inputs = [
        *leaves[:9],
        leaves[9] if skip else 0,
        None if skip else leaves[9],
        ssm,
        key,
        value,
        angle,
    ]
    terminal = states == "terminal"
    expected = attention(ref_inputs, [0, t], False)
    actual = mamba3_siso_combined(
        **inputs, Input_States=initial or None, return_final_states=terminal, chunk_size=16
    )
    if not terminal:
        actual, expected = (actual,), expected[:1]
    seeds = tuple(torch.randn_like(y) for y in actual)
    before = [v.clone() for v in seeds]
    want = torch.autograd.grad(expected, leaves, [v.double() for v in seeds])
    got = torch.autograd.grad(actual, values, seeds)
    for y, target in zip((*actual, *got), (*expected, *want), strict=True):
        err = (y.double() - target).abs()
        assert err.norm() <= 0.015 * target.norm()
        assert err.max() <= 0.04 * target.abs().max()
    assert all(torch.equal(v, s) for v, s in zip((*values, *seeds), (*old, *before), strict=True))
