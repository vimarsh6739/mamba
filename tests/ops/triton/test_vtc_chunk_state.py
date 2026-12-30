import pytest
import torch

from mamba_ssm.ops.triton.ssd_chunk_state import (
    _chunk_state_fwd,
    _chunk_state_reverse_primal,
    _chunk_state_vjp,
    _prune_state_tiles,
    chunk_state,
)


def test_reverse_tiles():
    configs = _chunk_state_reverse_primal.configs

    def widths(dtype, hdim=64, chunk_size=256):
        opts = dict(hdim=hdim, dstate=128, chunk_size=chunk_size, x_ptr=torch.empty(0, dtype=dtype))
        return {cfg.kwargs["BLOCK_SIZE_M"] for cfg in _prune_state_tiles(configs, opts)}

    assert 64 in widths(torch.bfloat16)
    assert 64 not in widths(torch.float32)
    assert 64 not in widths(torch.float16, hdim=32)
    assert 64 not in widths(torch.float16, chunk_size=64)


@pytest.mark.parametrize(
    "mode", ["plain", "flat", "packed", "mixed", "double", "short", "fp16", "bf16", "wide", "pipeline"]
)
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
    narrow = {"fp16": torch.float16, "bf16": torch.bfloat16, "mixed": torch.bfloat16}.get(mode)
    if mode in ("fp16", "bf16"):
        t, c, d, n = 231, 128, 64, 64
    if mode in ("wide", "pipeline"):
        # Check both candidates directly, including masked loads in the last
        # K tile. Neither correctness check should depend on which tile wins.
        t, c, d, n = 487, 256, 64, 128
        narrow = torch.float16 if mode == "wide" else torch.bfloat16
        width = 32 if mode == "wide" else 64
        configs = [
            cfg for cfg in _chunk_state_reverse_primal.configs
            if cfg.kwargs["BLOCK_SIZE_M"] == 64 and cfg.kwargs["BLOCK_SIZE_N"] == width
        ]
        assert len(configs) == 1
        monkeypatch.setattr(_chunk_state_reverse_primal, "configs", configs)
    B = torch.randn(2, t, 2, n, device="cuda") * 0.2
    x = torch.randn(2, t, h, d, device="cuda")
    if narrow is not None:
        B, x = B.to(narrow), x.to(narrow)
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
        if narrow is not None:
            error = (actual.double() - reference).abs()
            l2, linf = (0.003, 0.01) if narrow == torch.float16 else (0.015, 0.04)
            assert error.norm() <= l2 * reference.norm()
            assert error.max() <= linf * reference.abs().max()
        else:
            torch.testing.assert_close(actual.double(), reference, atol=atol, rtol=rtol)

    check(out, ref, atol=3e-6, rtol=3e-6)
    if narrow is not None:
        assert out.dtype == torch.float32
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
