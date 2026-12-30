import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.layernorm_gated import _layer_norm_bwd, _layer_norm_fwd


@pytest.mark.parametrize(
    "rms,before,bias_enabled",
    [(False, True, True), (True, False, True), (False, False, True), (False, False, False)],
)
@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gated_packed_outputs(rms, before, bias_enabled, private, dtype, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if private else "0")
    torch.manual_seed(24)
    x, z = torch.randn(2, 13, 194, device="cuda").to(dtype).unbind()
    x, z = x[:, :192], z[:, :192]
    w, b = torch.randn(2, 192, device="cuda").to(dtype).unbind()
    if not bias_enabled:
        b = None
    options = {"group_size": 64, "norm_before_gate": before, "is_rms_norm": rms}
    y, mean, rstd = _layer_norm_fwd(x, w, b, 1e-5, z, **options)
    leaves = [v.detach().double().requires_grad_() if v is not None else None for v in (x, w, b, z)]
    a, weight, bias, gate = leaves
    u = (a if before else a * F.silu(gate)).reshape(13, 3, 64)
    if not rms:
        u = u - u.mean(-1, keepdim=True)
    ref = (u / (u.square().mean(-1, keepdim=True) + 1e-5).sqrt()).reshape_as(a) * weight
    if bias is not None:
        ref = ref + bias
    if before:
        ref = ref * F.silu(gate)
    torch.testing.assert_close(y.double(), ref, atol=3e-6, rtol=3e-6)
    saved = [v for v in (x, w, b, z, mean, rstd) if v is not None]
    originals = [v.clone() for v in saved]
    for g in (torch.randn_like(y), torch.zeros_like(y)):
        seed = g.clone()
        dz, out = x.new_full((2, 13, 197), 9).unbind()
        *grads, value = _layer_norm_bwd(
            g,
            x,
            w,
            b,
            1e-5,
            mean,
            rstd,
            z,
            **options,
            recompute_output=True,
            dz=dz[:, :192],
            out=out[:, :192],
        )
        assert grads[-1].data_ptr() == dz.data_ptr() and value.data_ptr() == out.data_ptr()
        assert (dz[:, 192:] == 9).all() and (out[:, 192:] == 9).all()
        # Both kernels compute in FP32, even when storing into FP64.
        assert value.dtype == y.dtype == dtype
        torch.testing.assert_close(value.double(), ref, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(value.float(), y.float())
        assert (grads[2] is not None) == bias_enabled
        if private:
            # Returning the replayed output changes code generation. Verify
            # repeatability within both specializations independently.
            plain = _layer_norm_bwd(g, x, w, b, 1e-5, mean, rstd, z, **options)
            for a, b_plain in zip(grads, plain, strict=True):
                if a is not None:
                    torch.testing.assert_close(a.float(), b_plain.float())
                    if dtype == torch.float32:
                        assert torch.equal(a, b_plain)
            for _ in range(3):
                repeat = _layer_norm_bwd(g, x, w, b, 1e-5, mean, rstd, z, **options)
                assert all(
                    a is b if a is None else torch.equal(a, b) for a, b in zip(plain, repeat, strict=True)
                )
                tmp = torch.empty_like(out)
                replay = _layer_norm_bwd(
                    g, x, w, b, 1e-5, mean, rstd, z, **options, recompute_output=True, out=tmp[:, :192]
                )
                assert all(
                    a is b if a is None else torch.equal(a, b)
                    for a, b in zip([*grads, value], replay, strict=True)
                )
        expected = torch.autograd.grad(
            ref, [v for v in leaves if v is not None], g.double(), retain_graph=True
        )
        for tensors in (grads, plain) if private else (grads,):
            for got, want in zip((v for v in tensors if v is not None), expected, strict=True):
                assert got.dtype == dtype
                torch.testing.assert_close(got.double(), want, atol=5e-6, rtol=5e-6)
        assert torch.equal(seed, g)
        assert all(torch.equal(v, orig) for v, orig in zip(saved, originals))
