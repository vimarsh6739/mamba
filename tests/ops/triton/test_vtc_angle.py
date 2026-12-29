import math

import pytest
import torch
import triton
import triton.language as tl

from mamba_ssm.ops.triton.mamba3.angle_dt import angle_dt_bwd, angle_dt_fwd
from mamba_ssm.ops.triton.mamba3.utils import tanh_approx


@triton.jit
def _sample_ptx_tanh(x, out, n):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(out + offsets, tanh_approx(tl.load(x + offsets, offsets < n, 0.0)), offsets < n)


@pytest.mark.parametrize(
    "packed,initial,final",
    [(False, False, False), (False, True, True), (True, False, True), (True, True, False)],
)
def test_angle_vjp(packed, initial, final):
    torch.manual_seed(431)
    b, t, h, d = (1 if packed else 2), 149, 3, 13
    offsets = [0, 11, 86, t]
    cu = torch.tensor(offsets, dtype=torch.int32, device="cuda") if packed else None
    # Deliberately non-contiguous inputs and output seeds.
    angle = torch.randn(b, h, t, d, device="cuda").transpose(1, 2)
    dt = torch.rand(b, t, h, device="cuda").transpose(1, 2) * 0.04
    init = torch.randn(3 if packed else b, h, d, device="cuda") if initial else None
    values = [angle, dt] + ([init] if initial else [])
    orig = [v.clone() for v in values]
    outputs = angle_dt_fwd(angle, dt, init, 64, final, cu)
    if not final:
        outputs = (outputs,)
    leaves = [v.double().requires_grad_() for v in values]

    def reference(tanh):
        increments = tanh * math.pi * leaves[1].transpose(1, 2).unsqueeze(-1)
        parts = torch.split(increments.squeeze(0), [11, 75, 63]) if packed else increments.unbind()
        sums = []
        for i, piece in enumerate(parts):
            angles = piece.cumsum(0) + (leaves[2][i] if initial else 0.0)
            sums.append(torch.remainder(angles, 2 * math.pi))
        full = torch.cat(sums).unsqueeze(0) if packed else torch.stack(sums)
        return (full, torch.stack([s[-1] for s in sums])) if final else (full,)

    expected = reference(leaves[0].tanh())
    # Measure the original approximate instruction separately. Compare
    # all math against exact tanh, and the scan itself element by element.
    samples = torch.empty_like(angle)
    _sample_ptx_tanh[(triton.cdiv(angle.numel(), 256),)](angle, samples, angle.numel())
    scan_ref = reference(samples.double())
    for observed, ref, scan in zip(outputs, expected, scan_ref, strict=True):
        diff = (observed.double() - ref).abs()
        assert diff.norm() <= 1e-5 * ref.norm()
        assert diff.max() <= 3e-5 * ref.abs().max()
        torch.testing.assert_close(observed.double(), scan, atol=3e-6, rtol=1e-6)
    for make_seed in [torch.randn_like, torch.zeros_like]:
        seeds = [make_seed(o) for o in outputs]
        copies = [v.clone() for v in seeds]
        want = torch.autograd.grad(expected, leaves, [v.double() for v in seeds], retain_graph=True)
        grads = angle_dt_bwd(seeds[0], angle, dt, initial, 64, seeds[1] if final else None, cu)
        assert (grads[-1] is not None) == initial
        for actual, ref in zip(grads[: len(want)], want, strict=True):
            torch.testing.assert_close(actual.double(), ref, atol=5e-5, rtol=4e-6)
        assert all(torch.equal(a, b) for a, b in zip(values + seeds, orig + copies, strict=True))
