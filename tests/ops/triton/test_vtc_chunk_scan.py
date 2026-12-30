import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.ssd_chunk_scan import (
    _chunk_scan_fwd,
    _chunk_scan_fwd_training,
    _chunk_scan_vjp,
    _prune_scan_tiles,
    _scan_reverse,
    _scan_reverse_primal,
    chunk_scan,
)


def test_prune_scan_tiles():
    configs = _scan_reverse_primal.configs

    def wide(n=64, **kwargs):
        args = dict(x_ptr=torch.empty(0, dtype=torch.bfloat16), hdim=64, dstate=128,
                    chunk_size=256, HAS_Z=True, history_ptr=torch.empty(0))
        candidates = _prune_scan_tiles(configs, args, **kwargs)
        return {c.kwargs["BLOCK_SIZE_M"] for c in candidates
                if c.kwargs["BLOCK_SIZE_N"] == n and (n == 64 or c.num_stages == 2)}

    assert wide() == {32, 64}
    assert wide(dstate=64) == {32}
    assert wide(chunk_size=64) == wide(hdim=32) == wide(dstate=192) == set()
    fp32 = torch.empty(0, dtype=torch.float32)
    assert wide(x_ptr=fp32) == wide(32) == set()
    assert wide(32, x_ptr=fp32) == {16, 32}
    assert wide(32, x_ptr=fp32, dstate=64) == wide(32, x_ptr=fp32, history_ptr=None) == set()
    assert wide(history_ptr=None) == set()
    assert wide(history_ptr=None, HAS_Z=False) == {32, 64}


@pytest.mark.parametrize(
    "mode", ["gate", "plain", "flat", "packed", "mixed", "fp16", "bf16", "double", "short", "long", "long-half",
             "long-plain", "wide", "wide-half", "wide-state", "wide-plain", "wide-warps",
             "wide-float", "wide-square", "wide-saved", "wide-saved-half", "wide-packed", "wide-private"]
)
def test_vtc_chunk_scan(mode, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    torch.manual_seed(941)
    c, h, g, p, n = 64, 4, 2, 32, 32
    if mode == "short":
        # Cover a gated chunk shorter than the widest reverse K tile.
        c, p, mode = 32, 48, "gate"
    if mode.startswith("long"):
        # Multiple causal K tiles, with and without a gate.
        c, p, n = 128, 64, 64
        mode = {"long": "bf16", "long-half": "fp16", "long-plain": "plain"}[mode]
    unsaved = mode == "wide-plain"
    private = mode == "wide-private"
    packed_half = mode == "wide-packed"
    plain_half = unsaved or mode.startswith("wide-saved")
    if mode.startswith("wide"):
        # Run each new tile, with both saved and recomputed history. The
        # last K tile is partial for the wider state dimension.
        m, w, s = {"wide": (32, 4, 3), "wide-half": (32, 4, 4), "wide-state": (64, 4, 1),
                   "wide-plain": (64, 4, 3), "wide-warps": (64, 8, 4),
                   "wide-saved": (64, 4, 3), "wide-saved-half": (64, 4, 3),
                   "wide-packed": (64, 4, 3),
                   "wide-private": (64, 4, 3),
                   "wide-float": (16, 2, 2), "wide-square": (32, 4, 2)}[mode]
        c, p, n = (128, 64, 64) if m == 32 and s != 2 else (256, 64, 113)
        if unsaved:
            c = 128
        if mode in ("wide-saved-half", "wide-private"):
            p = 80  # Partial N tile, with and without a permuted grid.
        mode = "gate" if s == 2 else "fp16" if mode.endswith("-half") else "bf16"
        configs = [
            cfg for cfg in _scan_reverse_primal.configs
            if cfg.kwargs["BLOCK_SIZE_N"] == (32 if s == 2 else 64)
            and (cfg.kwargs["BLOCK_SIZE_M"], cfg.num_warps, cfg.num_stages) == (m, w, s)
        ]
        assert len(configs) == 1
        monkeypatch.setattr(_scan_reverse_primal, "configs", configs)
        monkeypatch.setattr(_scan_reverse(not plain_half, not (plain_half or packed_half)), "cache", {})
    mixed = mode == "mixed"
    narrow = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mode)
    double_scalars = mode == "double"
    if narrow is not None or double_scalars:
        mode = "plain" if plain_half else "gate"
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if mixed or private else "0")
    if mixed:
        c, p = 128, 80
        mode = "packed"
    if packed_half:
        mode = "packed"
    t = 2 * c - 25 if mode == "packed" else 2 * c

    def rand(*shape):
        return torch.randn(1, *shape, device="cuda")

    x = rand(t, h, p)
    dt = torch.rand(1, h, 2, c, device="cuda")
    logs = -(0.01 + dt * 0.1).cumsum(-1)
    if double_scalars:
        dt, logs = dt.double(), logs.double()
    if mode == "flat":
        # The primal's roundoff guard should pass gradients at equality.
        logs.zero_()
    C, states = rand(t, g, n) * 0.2, rand(2, h, p, n) * 0.2
    if mixed or packed_half:
        x, C, states = (v.bfloat16() for v in (x, C, states))
    if mode == "packed":
        ids = (torch.arange(t, device="cuda") // 43).int()[None, :]
        cb = rand(2, g, c, c) * 0.1
        D = torch.randn(h, device="cuda")
        values = [cb, x, dt, logs, C, states, D]
        if packed_half:
            # Public chunk_scan requires complete chunks. Check the
            # internal training path on a partial packed sequence.
            out, (_, history) = _chunk_scan_fwd_training(*values, seq_idx=ids)
            assert history.shape == x.shape and history.dtype == torch.float32
            saved = history.clone()
        else:
            out, _ = _chunk_scan_fwd(*values, seq_idx=ids)
            history = None
    else:
        B = rand(t, g, n) * 0.2
        if narrow is not None:
            B, C, x, states = (v.to(narrow) for v in (B, C, x, states))
        values = [B, C, x, dt, logs, states]
        if mode == "gate":
            D = torch.randn(h, p, device="cuda")
            values += [D.double() if double_scalars else D, rand(t, h, p).to(x.dtype)]
        out = chunk_scan(*(v.requires_grad_() for v in values))
        history = out.grad_fn.saved_tensors[-1]
        if c > 64 and not unsaved:
            assert history.shape == x.shape and history.dtype == torch.float32
            q = C.reshape(1, 2, c, g, n).repeat_interleave(h // g, dim=3)
            product = torch.einsum("bcihn,bchpn->bcihp", q.double(), states.double())
            torch.testing.assert_close(history.double(), product.reshape_as(x), atol=3e-6, rtol=3e-6)
            saved = history.clone()
        else:
            assert history is None
        if narrow is not None and mode == "gate":
            assert out.dtype == narrow
            assert out.grad_fn.saved_tensors[0].dtype == torch.float32
    original = [v.clone() for v in values]
    leaves = [v.detach().double().requires_grad_() for v in values]
    if mode == "packed":
        matrix, u, steps, decay, q, prev, skip = leaves
    else:
        key, q, u, steps, decay, prev, *extra = leaves
    outputs = []
    for k in range(2):
        sl = slice(k * c, min(t, (k + 1) * c))
        length = sl.stop - sl.start
        r = q[:, sl].repeat_interleave(2, dim=2)
        a = decay[:, :, k, :length]
        carry = a.exp()
        if mode == "packed":
            product = matrix[:, k, :, :length, :length].repeat_interleave(2, dim=1)
            carry = carry * (ids[:, None, sl] == (ids[:, None, sl.start - 1 : sl.start] if k else 0))
        else:
            product = torch.einsum("bihn,bjhn->bhij", r, key[:, sl].repeat_interleave(2, dim=2))
        scores = (product * (a.unsqueeze(-1) - a.unsqueeze(-2)).exp()).tril()
        outputs.append(
            torch.einsum("bhij,bhj,bjhp->bihp", scores, steps[:, :, k, :length], u[:, sl])
            + torch.einsum("bhi,bihn,bhpn->bihp", carry, r, prev[:, k])
        )
    ref = torch.cat(outputs, 1)
    if mode == "packed":
        ref = ref + u * skip[:, None]
    elif mode == "gate":
        ref = (ref + u * extra[0]) * F.silu(extra[1])

    def check(actual, reference, atol, rtol):
        if mixed or narrow is not None:
            error = (actual.double() - reference).abs()
            l2, peak = (0.003, 0.008) if narrow == torch.float16 else (0.015, 0.04)
            assert error.norm() <= l2 * reference.norm()
            assert error.max() <= peak * reference.abs().max()
        else:
            torch.testing.assert_close(actual.double(), reference, atol=atol, rtol=rtol)

    check(out, ref, atol=6e-6, rtol=5e-6)
    for seed in (torch.randn_like(out), torch.zeros_like(out)):
        copy = seed.clone()
        want = torch.autograd.grad(ref, leaves, seed.double(), retain_graph=True)
        if mode == "packed":
            grads = _chunk_scan_vjp(*values[:6], seed, D=D, seq_idx=ids, history=history)[:-1]
            if history is not None:
                assert torch.equal(history, saved)
        else:
            grads = torch.autograd.grad(out, values, seed, retain_graph=True)
            if narrow is not None and mode == "gate":
                # Autograd casts results to the input type. Check the
                # actual destination types of the generated VJP as well.
                out_x, _, _, cb, *_ = out.grad_fn.saved_tensors
                direct = _chunk_scan_vjp(cb, x, dt, logs, C, states, seed, D=values[-2], z=values[-1],
                                         out_x=out_x, history=history)
                assert all(buf.dtype == torch.float32 for buf in direct[:-1])
                assert direct[-1].dtype == narrow
                assert torch.equal(direct[-1], grads[-1])
            if private:
                again = torch.autograd.grad(out, values, seed, retain_graph=True)
                assert all(torch.equal(u, v) for u, v in zip(grads, again, strict=True))
            if history is not None:
                assert torch.equal(history, saved)
        if mixed:
            for _ in range(3):
                again = _chunk_scan_vjp(*values[:6], seed, D=D, seq_idx=ids)[:-1]
                assert all(torch.equal(u, v) for u, v in zip(grads, again, strict=True))
        for actual, expected in zip(grads, want, strict=True):
            if mixed:
                assert actual.dtype == torch.float32
            check(actual, expected, atol=2e-5, rtol=6e-6)
        assert torch.equal(seed, copy)
        assert all(torch.equal(v, a) for v, a in zip(values, original))
