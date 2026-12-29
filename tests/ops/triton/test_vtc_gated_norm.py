import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.layernorm_gated import _layer_norm_bwd, _layer_norm_fwd


@pytest.mark.parametrize("rms,before", [(False, True), (True, False), (False, False)])
def test_gated_packed_outputs(rms, before):
    torch.manual_seed(24)
    x, z = torch.randn(2, 13, 194, device="cuda").unbind()
    x, z = x[:, :192], z[:, :192]
    w, b = torch.randn(2, 192, device="cuda").unbind()
    options = dict(group_size=64, norm_before_gate=before, is_rms_norm=rms)
    y, mean, rstd = _layer_norm_fwd(x, w, b, 1e-5, z, **options)
    a, weight, bias, gate = [v.double().requires_grad_() for v in (x, w, b, z)]
    u = (a if before else a * F.silu(gate)).reshape(13, 3, 64)
    if not rms:
        u = u - u.mean(-1, keepdim=True)
    ref = (u / (u.square().mean(-1, keepdim=True) + 1e-5).sqrt()).reshape_as(a) * weight + bias
    if before:
        ref = ref * F.silu(gate)
    torch.testing.assert_close(y.double(), ref, atol=3e-6, rtol=3e-6)
    saved = [v for v in (x, w, b, z, mean, rstd) if v is not None]
    originals = [v.clone() for v in saved]
    for g in (torch.randn_like(y), torch.zeros_like(y)):
        seed = g.clone()
        dz, out = x.new_full((2, 13, 197), 9).unbind()
        *grads, value = _layer_norm_bwd(
            g, x, w, b, 1e-5, mean, rstd, z, **options,
            recompute_output=True, dz=dz[:, :192], out=out[:, :192],
        )
        assert grads[-1].data_ptr() == dz.data_ptr() and value.data_ptr() == out.data_ptr()
        assert (dz[:, 192:] == 9).all() and (out[:, 192:] == 9).all()
        torch.testing.assert_close(value, y)
        expected = torch.autograd.grad(ref, (a, weight, bias, gate), g.double(), retain_graph=True)
        for got, want in zip(grads, expected, strict=True):
            torch.testing.assert_close(got.double(), want, atol=5e-6, rtol=5e-6)
        assert torch.equal(seed, g)
        assert all(torch.equal(v, orig) for v, orig in zip(saved, originals))
