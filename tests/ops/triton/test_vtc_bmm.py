import pytest
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from mamba_ssm.ops.triton.ssd_bmm import (
    _bmm_chunk_bwd,
    _bmm_chunk_fwd,
    _bmm_chunk_fwd_kernel,
    _bmm_full_m_primal,
    _bmm_reverse_primal,
    _bmm_split_primal,
    _bmm_chunk_vjp,
    init_to_zero,
)


@pytest.mark.parametrize(
    "grouped, private, double_a",
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
)
def test_bmm_chunk(grouped, private, double_a, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if private else "0")
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    torch.manual_seed(313)
    c, t, d = (128, 231, 48) if private else (64, 103, 48)
    shape = (2, t, 2, d) if grouped else (2, t, d)
    a, b = torch.randn(2, *shape, device="cuda").unbind()
    if double_a:
        a = a.double()
    seq = (torch.arange(t, device="cuda") // 25).int().expand(2, -1).contiguous() if grouped else None
    result = _bmm_chunk_fwd(a, b, c, seq_idx=seq)
    ra, rb = [v.detach().double().requires_grad_() for v in (a, b)]

    def chunks(v):
        v = F.pad(v.reshape(2, t, -1, d), (0, 0, 0, 0, 0, 2 * c - t))
        return v.reshape(2, 2, c, -1, d).transpose(2, 3)

    ref = (chunks(ra) @ chunks(rb).transpose(-1, -2)).reshape_as(result)
    if grouped:
        ids = F.pad(seq, (0, 2 * c - t), value=-1).reshape(2, 2, 1, c)
        mask = ids.unsqueeze(-1) == ids.unsqueeze(-2)
        ref = ref * mask
    torch.testing.assert_close(result.double(), ref, atol=8e-6, rtol=3e-6)
    for seed in (torch.randn_like(result), torch.zeros_like(result)):
        original = [v.clone() for v in (a, b, seed)]
        expected = torch.autograd.grad(ref, (ra, rb), seed.double(), retain_graph=True)
        da, db = _bmm_chunk_vjp(a, b, seed, seq)
        assert (da.dtype, db.dtype) == (a.dtype, b.dtype)
        if private:
            for _ in range(3):
                again = _bmm_chunk_vjp(a, b, seed, seq)
                assert torch.equal(again[0], da) and torch.equal(again[1], db)
        for got, want in zip((da, db), expected):
            torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=3e-6)
        g = seed * mask if grouped else seed
        one = _bmm_chunk_bwd(a, g)
        torch.testing.assert_close(one.double(), expected[1], atol=1e-5, rtol=3e-6)
        residual = torch.randn_like(a)
        prior = residual.clone()
        out = a.new_full((*shape[:-1], d + 3), 99)
        grad = _bmm_chunk_bwd(b, g.transpose(-1, -2), residual, out[..., :d])
        assert grad.data_ptr() == out.data_ptr() and (out[..., d:] == 99).all()
        torch.testing.assert_close(grad.double(), expected[0] + prior.double(), atol=1e-5, rtol=3e-6)
        assert torch.equal(residual, prior)
        assert all(torch.equal(x, y) for x, y in zip((a, b, seed), original))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bmm_wide_reduction_tail(dtype):
    # Small integers make the input, products and FP32 sums exact. Exercise
    # both a full 128-row chunk and the mask on the final chunk.
    torch.manual_seed(314)
    a, b = torch.randint(-2, 3, (2, 2, 229, 2, 64), device="cuda").to(dtype).unbind()
    seed = torch.randint(-2, 3, (2, 2, 2, 128, 128), device="cuda").to(dtype)
    original = seed.clone()
    x, y = [v.double().requires_grad_() for v in (a, b)]

    def chunks(value):
        padded = F.pad(value, (0, 0, 0, 0, 0, 27))
        return padded.reshape(2, 2, 128, 2, 64).transpose(2, 3)

    ref = chunks(x) @ chunks(y).transpose(-1, -2)
    expected = torch.autograd.grad(ref, (x, y), seed.double())
    grads = _bmm_chunk_vjp(a, b, seed, grads_in_fp32=True)
    for grad, want in zip(grads, expected):
        torch.testing.assert_close(grad, want.float(), rtol=0, atol=0)
    assert torch.equal(_bmm_chunk_bwd(a, seed), expected[1].to(dtype))
    assert torch.equal(seed, original)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bmm_final_cast(dtype):
    # Exact integer products with sums large enough to expose an early cast.
    gen = torch.Generator(device="cuda").manual_seed(501)
    a = torch.randint(-32, 33, (2, 211, 48), generator=gen, device="cuda").to(dtype)
    g = torch.randint(-32, 33, (2, 2, 128, 128), generator=gen, device="cuda").to(dtype)
    padded = F.pad(a.double(), (0, 0, 0, 45)).view(2, 2, 128, 48)
    expected = (g.double().transpose(-1, -2) @ padded).view(2, 256, 48)[:, :211].float()
    assert (expected.to(dtype).float() != expected).any()
    for seed, want in ((g, expected), (torch.zeros_like(g), torch.zeros_like(expected))):
        incoming = seed.clone()
        assert torch.equal(_bmm_chunk_bwd(a, seed), want.to(dtype))
        out = torch.empty_like(a)
        assert _bmm_chunk_bwd(a, seed, out=out) is out
        assert torch.equal(out, want.to(dtype))
        wide = torch.empty_like(a, dtype=torch.float32)
        assert _bmm_chunk_bwd(a, seed, out=wide) is wide
        assert torch.equal(wide, want)
        bias = torch.full_like(wide, 0.25)
        assert torch.equal(_bmm_chunk_bwd(a, seed, residual=bias), (want + bias).to(dtype))
        assert torch.equal(seed, incoming)


def test_bmm_split_primal(monkeypatch):
    # Check the alternative primal itself, even though an output-free
    # reverse launch elides the forward atomic adds.
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    gen = torch.Generator(device="cuda").manual_seed(502)
    c, t, k = 229, 411, 113
    a, b = torch.randint(-8, 9, (2, 2, t, k), device="cuda", generator=gen).float().unbind()
    y = a.new_zeros(2, 2, c, c)
    _bmm_chunk_fwd_kernel.fn[(triton.cdiv(c, 64) * triton.cdiv(k, 32), 2, 2)](
        a, b, y, None, t, c, k, 1,
        a.stride(0), k, 0, 1, b.stride(0), k, 0, 1,
        y.stride(0), y.stride(1), 0, c, 1, 0, 0,
        False, tl.float32, HAS_SEQ_IDX=False, SPLIT_K=True,
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, num_warps=4,
    )
    x, z = [F.pad(v.double(), (0, 0, 0, 2 * c - t)).view(2, 2, c, k) for v in (a, b)]
    assert torch.equal(y, (x @ z.transpose(-1, -2)).float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bmm_split_gradients(dtype, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "0")
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    gen = torch.Generator(device="cuda").manual_seed(503)
    c, t, k = 229, 411, 113
    a, b = torch.randint(-16, 17, (2, 2, t, 2, k), generator=gen, device="cuda").to(dtype).unbind()
    seed = torch.randint(-16, 17, (2, 2, 2, c, c), generator=gen, device="cuda").to(dtype)
    x, y = [v.double().requires_grad_() for v in (a, b)]

    def chunks(v):
        padded = F.pad(v, (0, 0, 0, 0, 0, 2 * c - t))
        return padded.view(2, 2, c, 2, k).transpose(2, 3)

    product = chunks(x) @ chunks(y).transpose(-1, -2)
    for g in (seed, torch.zeros_like(seed)):
        original = g.clone()
        da, db = torch.autograd.grad(product, (x, y), g.double(), retain_graph=True)
        got = _bmm_chunk_vjp(a, b, g, grads_in_fp32=True)
        assert torch.equal(got[0], da.float()) and torch.equal(got[1], db.float())
        assert torch.equal(_bmm_chunk_bwd(a, g), db.to(dtype))
        wide = torch.empty_like(a, dtype=torch.float32)
        assert _bmm_chunk_bwd(a, g, out=wide) is wide
        assert torch.equal(wide, db.float())
        assert torch.equal(g, original)


def test_bmm_init_to_zero_hook():
    # External autotuners may import the original hook, even though the
    # generated BMM initializes its own destinations.
    target, untouched = torch.ones(2, 8).unbind()
    hook = init_to_zero(("gradient", "unused"))
    for value in (3, 9):
        target.fill_(value)
        hook({"gradient": target, "unused": None, "primal": untouched})
        assert not target.count_nonzero()
        assert torch.all(untouched == 1)

def test_bmm_reverse_tiles():
    from mamba_ssm.utils.determinism import tile_bounds

    assert _bmm_reverse_primal.fn is _bmm_chunk_fwd_kernel.fn
    assert _bmm_reverse_primal is not _bmm_chunk_fwd_kernel
    assert _bmm_full_m_primal.fn is _bmm_chunk_fwd_kernel.fn
    assert _bmm_split_primal.fn is _bmm_chunk_fwd_kernel.fn
    for config in _bmm_full_m_primal.configs:
        assert config.kwargs["BLOCK_SIZE_M"] >= 128
        assert config.kwargs["BLOCK_SIZE_K"] >= 64
    # Private cotangents must cover every trial, even when the winning
    # configuration or the forward pass would need fewer copies.
    rows, cols = tile_bounds(_bmm_reverse_primal, 103, 65)
    for config in _bmm_reverse_primal.configs:
        assert rows * config.kwargs["BLOCK_SIZE_M"] >= 103
        assert cols * config.kwargs["BLOCK_SIZE_N"] >= 65
