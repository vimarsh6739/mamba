import pytest
import torch

from mamba_ssm.ops.triton.ssd_chunk_state import (
    _chunk_state_fwd,
    _chunk_state_vjp,
    chunk_state,
)


@pytest.mark.parametrize("mode", ["plain", "flat", "packed", "mixed", "double", "short"])
def test_vtc_chunk_state(mode, monkeypatch):
    mixed = mode == "mixed"
    packed = mixed or mode == "packed"
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if mixed else "0")
    torch.manual_seed(173)
    t, h, c, d, n = (231, 4, 128, 80, 80) if mixed else (103, 4, 64, 48, 32)
    if mode == "short":
        # Exercise a partial final chunk with K tiles wider than a chunk
        # and tails in both output dimensions.
        t, c, d, n = 49, 32, 33, 17
    B = torch.randn(2, t, 2, n, device="cuda") * 0.2
    x = torch.randn(2, t, h, d, device="cuda")
    if mixed:
        B, x = B.bfloat16(), x.bfloat16()
    dt = torch.rand(2, h, 2, c, device="cuda")
    decay = -(0.01 + dt * 0.1).cumsum(-1)
    if mode == "double":
        # The dot accumulator is FP32. Its right operand and decay
        # parameters can still be stored in double precision.
        B, dt, decay = B.double(), dt.double(), decay.double()
    if mode == "flat":
        # Zero decay puts every pair on the active clamp boundary.
        decay.zero_()
    if packed:
        # Exercise the forward kernel's clamp beyond the usual decreasing decay.
        decay = torch.randn_like(dt)
    values = [v.requires_grad_() for v in (B, x, dt, decay)]
    originals = [v.clone() for v in values]
    ids = (torch.arange(t, device="cuda") // 23).int().expand(2, -1).contiguous()
    out = _chunk_state_fwd(*values, seq_idx=ids) if packed else chunk_state(*values)
    leaves = [v.detach().double().requires_grad_() for v in values]
    b, u, delta, logs = leaves
    refs = []
    for k in range(2):
        sl = slice(k * c, min(t, (k + 1) * c))
        factor = delta[:, :, k] * (logs[:, :, k, -1:] - logs[:, :, k]).clamp_max(0).exp()
        factor = factor[..., : sl.stop - sl.start]
        if packed:
            factor = factor * (ids[:, None, sl] == ids[:, None, sl.stop - 1 : sl.stop])
        refs.append(
            torch.einsum("bht,bthp,bthn->bhpn", factor, u[:, sl], b[:, sl].repeat_interleave(2, dim=2))
        )
    ref = torch.stack(refs, dim=1)

    def check(actual, reference, atol, rtol):
        if mixed:
            error = (actual.double() - reference).abs()
            assert error.norm() <= 0.015 * reference.norm()
            assert error.max() <= 0.04 * reference.abs().max()
        else:
            torch.testing.assert_close(actual.double(), reference, atol=atol, rtol=rtol)

    check(out, ref, atol=3e-6, rtol=3e-6)
    for g in (torch.randn_like(out), torch.zeros_like(out)):
        seed = g.clone()
        expected = torch.autograd.grad(ref, leaves, g.double(), retain_graph=True)
        grads = (
            _chunk_state_vjp(*values, g, ids)
            if packed
            else torch.autograd.grad(out, values, g, retain_graph=True)
        )
        if mixed:
            for _ in range(3):
                again = _chunk_state_vjp(*values, g, ids)
                assert all(torch.equal(u, v) for u, v in zip(grads, again, strict=True))
        for grad, want in zip(grads, expected, strict=True):
            if mixed:
                assert grad.dtype == torch.float32
            check(grad, want, atol=2e-5, rtol=5e-6)
        assert all(torch.equal(v, a) for v, a in zip(values, originals))
        assert torch.equal(seed, g)
