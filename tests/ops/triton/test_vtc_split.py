"""Exercise packed SwiGLU and scan gradients in the optional Mamba2 wrapper."""

import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined


def oracle(values, groups, norm_before_gate):
    """Differentiable depthwise convolution, full attention matrix and projection."""
    w = values["conv1d_weight"]
    h, p = values["D"].shape
    d = h * p
    t = values["zxbcdt"].shape[1]
    packed = values["zxbcdt"]
    mlp, z, xbc, dt = packed.split([packed.shape[-1] - d - w.shape[0] - h, d, w.shape[0], h], -1)
    xbc = F.conv1d(
        xbc.transpose(1, 2), w[:, None], values["conv1d_bias"], padding=w.shape[1] - 1, groups=w.shape[0]
    )
    xbc = F.silu(xbc[:, :, :t].transpose(1, 2))
    x = xbc[..., :d].unflatten(-1, (h, p))
    b, c = (
        m.unflatten(-1, (groups, -1)).repeat_interleave(h // groups, 2) for m in xbc[..., d:].chunk(2, -1)
    )
    dt = F.softplus(dt + values["dt_bias"])
    a = (dt * values["A"]).transpose(1, 2).cumsum(-1)
    decay = (a.unsqueeze(-1) - a.unsqueeze(-2)).tril().exp().tril()
    state = values["initial_states"]
    scores = torch.einsum("bthn,bshn->bhts", c, b) * decay
    y = torch.einsum("bhts,bsh,bshp->bthp", scores, dt, x)
    y = y + torch.einsum("bht,bthn,bhpn->bthp", a.exp(), c, state)
    y = (y + values["D"] * x).flatten(-2)
    last = state * a[..., -1, None, None].exp() + torch.einsum(
        "bht,bth,bthp,bthn->bhpn", decay[:, :, -1], dt, x, b
    )
    if not norm_before_gate:
        y = y * F.silu(z)
    if "rmsnorm_weight" in values:
        grouped = y.unflatten(-1, (groups, -1))
        y = (grouped * (grouped.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).flatten(-2)
        y = y * values["rmsnorm_weight"]
    if norm_before_gate:
        y = y * F.silu(z)
    left, right = mlp.chunk(2, -1)
    y = torch.cat([F.silu(left) * right, y], -1)
    if "outproj_weight" in values:
        y = F.linear(y, values["outproj_weight"], values["outproj_bias"])
    return y, last


@pytest.mark.parametrize("norm,projection", [(False, False), (False, True), (True, False), (True, True)])
def test_split_ssd(norm, projection, monkeypatch):
    pytest.importorskip("causal_conv1d")
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    torch.manual_seed(193)
    t, h, p, n, g, extra = 103, 8, 32, 32, 2, 16
    width = h * p + 2 * g * n

    def rand(*shape):
        return torch.randn(*shape, device="cuda") * 0.3

    data = {
        "zxbcdt": rand(1, t, 2 * extra + h * p + width + h),
        "conv1d_weight": rand(width, 4),
        "conv1d_bias": rand(width),
        "dt_bias": rand(h) - 2,
        "A": -0.2 - torch.rand(h, device="cuda"),
        "D": rand(h, p),
        "initial_states": rand(1, h, p, n),
    }
    if norm:
        data["rmsnorm_weight"] = 1 + rand(h * p)
    if projection:
        data["outproj_weight"] = rand(48, h * p + extra)
        data["outproj_bias"] = rand(48)
    leaves = {name: v.cpu().double().requires_grad_() for name, v in data.items()}
    actual = tuple(v.requires_grad_() for v in data.values())
    original = [v.clone() for v in actual]
    expected = oracle(leaves, g, norm_before_gate=projection)
    ys = mamba_split_conv1d_scan_combined(
        **data, chunk_size=64, ngroups=g, return_final_states=True, norm_before_gate=projection
    )
    seeds = [torch.randn_like(v) for v in ys]
    saved = [v.clone() for v in seeds]
    want = torch.autograd.grad(expected, tuple(leaves.values()), [v.cpu().double() for v in seeds])
    got = torch.autograd.grad(ys, actual, seeds)
    for name, v, target in zip(("output", "terminal", *data), (*ys, *got), (*expected, *want), strict=True):
        error = (v.cpu().double() - target).abs()
        assert error.norm() <= 1e-5 * target.norm(), name
        assert error.max() <= 3e-5 * target.abs().max(), name
    assert all(torch.equal(a, b) for a, b in zip((*actual, *seeds), (*original, *saved), strict=True))
