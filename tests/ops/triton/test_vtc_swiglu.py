import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.k_activations import _swiglu_bwd, swiglu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_swiglu_vjp(dtype):
    torch.manual_seed(19)
    xy = torch.randn(3, 7, 276, device="cuda", dtype=dtype)[..., :258].requires_grad_()
    original = xy.detach().clone()
    ref = xy.detach().double().requires_grad_()
    x, y = ref.chunk(2, -1)
    expected = F.silu(x) * y
    out = swiglu(xy)
    tol = {torch.float32: 2e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
    torch.testing.assert_close(out.double(), expected, rtol=tol, atol=tol)
    for g in (torch.randn_like(out), torch.zeros_like(out)):
        seed = g.clone()
        (want,) = torch.autograd.grad(expected, ref, g.double(), retain_graph=True)
        (got,) = torch.autograd.grad(out, xy, g, retain_graph=True)
        torch.testing.assert_close(got.double(), want, rtol=tol, atol=tol)
        # The split projection path supplies both destinations with padding.
        storage = xy.new_full((3, 7, 270), 17)
        recomputed = xy.new_full((3, 7, 140), -5)
        grad, value = _swiglu_bwd(xy.detach(), g, storage[..., :258], True, recomputed[..., :129])
        assert grad.data_ptr() == storage.data_ptr() and value.data_ptr() == recomputed.data_ptr()
        torch.testing.assert_close(grad.double(), want, rtol=tol, atol=tol)
        torch.testing.assert_close(value, out)
        assert (storage[..., 258:] == 17).all() and (recomputed[..., 129:] == -5).all()
        assert torch.equal(g, seed) and torch.equal(xy, original)
        if not g.count_nonzero():
            assert not grad.count_nonzero() and not got.count_nonzero()


@pytest.mark.parametrize("width", [7, 256, 1153])
def test_packed_swiglu_multiple_tiles(width):
    # The second derivative half starts at N, even on the last partial tile.
    torch.manual_seed(56)
    xy = torch.randn(17, 2 * width, device="cuda")
    ref = xy.double().requires_grad_()
    x, y = ref.chunk(2, -1)
    seed = torch.randn_like(xy[:, :width])
    original = seed.clone()
    (want,) = torch.autograd.grad(F.silu(x) * y, ref, seed.double())
    got = _swiglu_bwd(xy, seed)
    torch.testing.assert_close(got.double(), want, rtol=2e-6, atol=2e-6)
    grad, value = _swiglu_bwd(xy, seed, recompute_output=True)
    torch.testing.assert_close(grad.double(), want, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(value.double(), F.silu(x) * y, rtol=2e-6, atol=2e-6)
    assert torch.equal(seed, original)
