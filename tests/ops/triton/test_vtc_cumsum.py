import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.ssd_chunk_state import (
    _chunk_cumsum_bwd,
    _chunk_cumsum_fwd,
    _chunk_cumsum_vjp,
)


@pytest.mark.parametrize(
    "softplus,bias,private", [(True, True, False), (False, False, False), (True, True, True), (False, True, False)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cumsum_vjp(softplus, bias, private, dtype, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", str(int(private)))
    torch.manual_seed(70)
    dt = torch.randn(2, 103, 7, device="cuda").to(dtype)[..., :5]
    dt[:, 0, 0] = 100  # the linear softplus branch must not see 0 * exp(100)
    A = -torch.rand(5, device="cuda").to(dtype)
    b = torch.randn_like(A) if bias else None
    limit = (0.2, 1.2)
    ref = [v.detach().double().requires_grad_() for v in (dt, A, b) if v is not None]
    step = ref[0] + ref[2] if bias else ref[0]
    if softplus:
        step = F.softplus(step)
    step = F.pad(step.clamp(*limit).transpose(1, 2), (0, 25)).reshape(2, 5, 2, 64)
    increments = step * ref[1][None, :, None, None]
    prefix = increments.cumsum(-1)
    args = (dt, A, b, softplus, limit)
    cs, out = _chunk_cumsum_fwd(dt, A, 64, b, softplus, limit)
    torch.testing.assert_close(cs.double(), prefix, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(out.double(), step, atol=1e-6, rtol=1e-6)
    for live in ((0, 1), (0,), (1,), ()):
        seeds = [torch.randn_like(x) if i in live else torch.zeros_like(x) for i, x in enumerate((cs, out))]
        originals = [x.clone() for x in seeds]
        for fun, decay in ((_chunk_cumsum_vjp, prefix), (_chunk_cumsum_bwd, increments)):
            want = torch.autograd.grad((decay, step), ref, [v.double() for v in seeds], retain_graph=True)
            buffer = dt.new_full((2, 103, 8), 17)
            got = fun(*seeds, *args, ddt=buffer[..., :5])
            assert got[0].data_ptr() == buffer.data_ptr() and (buffer[..., 5:] == 17).all()
            assert (got[2] is not None) == bias
            assert got[0].dtype == dtype and got[1].dtype == torch.float32
            if bias:
                assert got[2].dtype == torch.float32
            if 0 not in live:
                # The processed steps do not depend on the decay rate.
                assert not got[1].count_nonzero()
            for grad, expected in zip(got[: len(want)], want, strict=True):
                torch.testing.assert_close(grad.double(), expected, atol=3e-5, rtol=3e-6)
            assert all(torch.equal(x, y) for x, y in zip(seeds, originals))


def test_clamp_endpoints():
    # Like torch.clamp and SSD's strict out-of-range check, both endpoints
    # propagate gradients. Keep this case separate from random interior inputs.
    values = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0], device="cuda").reshape(1, 5, 1)
    rate = torch.tensor([-0.5], device="cuda")
    prefix, steps = _chunk_cumsum_fwd(values, rate, 8, dt_limit=(0.0, 1.0))
    g = torch.arange(8.0, device="cuda").reshape_as(steps)
    actual, _, _ = _chunk_cumsum_vjp(torch.zeros_like(prefix), g, values, rate, dt_limit=(0.0, 1.0))
    leaf = values.double().requires_grad_()
    (expected,) = torch.autograd.grad(leaf.clamp(0.0, 1.0), leaf, g.flatten()[:5].reshape_as(leaf).double())
    torch.testing.assert_close(actual.double(), expected, atol=0, rtol=0)
