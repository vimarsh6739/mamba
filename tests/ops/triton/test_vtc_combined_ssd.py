import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.ssd_combined import (
    _mamba_chunk_scan_combined_bwd,
    _mamba_chunk_scan_combined_fwd,
    mamba_chunk_scan_combined,
)


def reference(x, dt, A, B, C, D=None, z=None, dt_bias=None, initial_states=None, seq_idx=None):
    if dt_bias is not None:
        dt = F.softplus(dt + dt_bias)
    dt = dt.clamp(0.001, 1.75)
    b, t, h, p = x.shape
    state = x.new_zeros(b, h, p, B.shape[-1]) if initial_states is None else initial_states
    outputs = []
    for i in range(t):
        if seq_idx is not None and i:
            state = state * (seq_idx[:, i] == seq_idx[:, i - 1])[:, None, None, None]
        u = x[:, i]
        key = B[:, i].repeat_interleave(h // B.shape[2], 1)
        query = C[:, i].repeat_interleave(h // C.shape[2], 1)
        state = state * (A * dt[:, i]).exp()[..., None, None] + dt[:, i, :, None, None] * u.unsqueeze(
            -1
        ) * key.unsqueeze(-2)
        out = (state * query.unsqueeze(-2)).sum(-1)
        if D is not None:
            out = out + u * (D[:, None] if D.ndim == 1 else D)
        if z is not None:
            out = out * F.silu(z[:, i])
        outputs.append(out)
    return torch.stack(outputs, 1), state


@pytest.mark.parametrize("config", ["plain", "gated", "packed", "buffers", "bf16", "fp32-state"])
def test_generated_ssd(config, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    torch.manual_seed(739)
    b, t, h, g, p, n, c = 1, 103, 4, 2, 32, 32, 64

    def rand(*shape):
        return torch.randn(shape, device="cuda")

    raw = config == "buffers"
    mixed = config in ("bf16", "fp32-state")
    if config == "fp32-state":
        monkeypatch.setenv("MAMBA_DETERMINISTIC", "1")
    ids = (torch.arange(t, device="cuda") // 27).int()[None, :] if config == "packed" else None
    values = {
        "x": rand(b, t, h, p) * 0.3,
        "dt": rand(b, t, h) - 1.0,
        "A": -0.05 - 0.3 * torch.rand(h, device="cuda"),
        "B": rand(b, t, g, n) * 0.2,
        "C": rand(b, t, g, n) * 0.2,
    }
    if config != "plain":
        values.update(
            D=rand(h) if ids is None else rand(h, p),
            z=rand(b, t, h, p),
            dt_bias=rand(h),
            initial_states=rand(b, h, p, n) * 0.2,
        )
    if mixed:
        for name in ("x", "dt", "B", "C", "z", "dt_bias"):
            values[name] = values[name].bfloat16()
    for v in values.values():
        v.requires_grad_(not raw)
    orig = [v.clone() for v in values.values()]
    ref = {k: v.detach().double().requires_grad_() for k, v in values.items()}
    expected = reference(**ref, seq_idx=ids)
    flags = {"chunk_size": c, "dt_limit": (0.001, 1.75), "dt_softplus": config != "plain", "seq_idx": ids}
    if config == "fp32-state":
        flags["state_dtype"] = torch.float32
    if raw:
        out, pre_gate, *_, final = _mamba_chunk_scan_combined_fwd(**values, **flags)
        ys = (out, final)
    else:
        ys = mamba_chunk_scan_combined(**values, **flags, return_final_states=True)
    l2, peak = (0.015, 0.04) if mixed else (1e-5, 3e-5)

    def check(name, actual, target):
        diff = (actual.double() - target).abs()
        assert diff.norm() <= l2 * target.norm(), name
        assert diff.max() <= peak * target.abs().max(), name

    for y, target in zip(ys, expected, strict=True):
        if not mixed:
            torch.testing.assert_close(y.double(), target, atol=4e-6, rtol=4e-6)
        check("output", y, target)
    for make in [torch.randn_like, torch.zeros_like]:
        seeds = tuple(make(y) for y in ys)
        copies = tuple(v.clone() for v in seeds)
        want = torch.autograd.grad(
            expected, tuple(ref.values()), [g.double() for g in seeds], retain_graph=True
        )
        if raw:
            padded = {
                k: v.new_full((*v.shape[:-1], v.shape[-1] + 5), 11)
                for k, v in values.items()
                if k in ("x", "dt", "B", "C", "z")
            }
            buffers = {"d" + k: v[..., :-5] for k, v in padded.items()}
            *grads, outz = _mamba_chunk_scan_combined_bwd(
                seeds[0],
                out=pre_gate,
                dfinal_states=seeds[1],
                recompute_output=True,
                **values,
                **flags,
                **buffers,
            )
            torch.testing.assert_close(outz, ys[0], atol=3e-6, rtol=3e-6)
            for key, actual in zip(values, grads):
                if key in padded:
                    assert actual.data_ptr() == padded[key].data_ptr()
                    assert (padded[key][..., -5:] == 11).all()
        else:
            grads = torch.autograd.grad(ys, tuple(values.values()), seeds, retain_graph=True)
        if config == "fp32-state":
            again = torch.autograd.grad(ys, tuple(values.values()), seeds, retain_graph=True)
            assert all(torch.equal(a, b) for a, b in zip(grads, again, strict=True))
        for name, actual, target in zip(values, grads, want, strict=True):
            check(name, actual, target)
        assert all(torch.equal(v, o) for v, o in zip((*values.values(), *seeds), (*orig, *copies)))
