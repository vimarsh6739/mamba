import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.layer_norm import layer_norm_fn, layer_norm_linear_fn


@pytest.mark.parametrize("variant", ["plain", "parallel", "dropout", "scale", "linear", "mixed", "double",
                                     "unrolled", "wide"])
@pytest.mark.parametrize("private", [False, True])
def test_vtc_layer_norm(variant, private, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if private else "0")
    torch.manual_seed(42)
    n, d = 21, 113
    if variant in ("unrolled", "wide"):
        import triton
        from mamba_ssm.ops.triton.layer_norm import _norm_reverse_primal

        if variant == "wide":
            n, d = 128, 2039
            config = triton.Config({"BLOCK_M": 8}, num_warps=16, num_stages=1)
        else:
            n = 768
            config = triton.Config({"BLOCK_M": 4}, num_warps=4, num_stages=1)
        variant = "parallel"
        monkeypatch.setattr(_norm_reverse_primal, "configs", [config])

    storage = torch.float64 if variant == "double" else torch.float32

    def rand(*shape, dtype=storage):
        return torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)

    x = rand(n, d, dtype=torch.float16 if variant == "mixed" else storage)
    w, b = rand(d), rand(d)
    args = [x, w, b]
    ref_x = x.double()
    rms = variant in ("mixed", "scale")
    if variant == "plain":
        result = (layer_norm_fn(x, w, b),)
    else:
        res = rand(n, d)
        args.append(res)
        if variant == "linear":
            mat, bias = rand(9, d), rand(9)
            args.extend([mat, bias])
            result = layer_norm_linear_fn(x, w, b, mat, bias, res, prenorm=True)
        else:
            parallel = variant in ("parallel", "dropout", "double")
            x1, w1, b1 = (rand(n, d), rand(d), rand(d)) if parallel else (None, None, None)
            p = 0.25 if variant == "dropout" else 0.0
            scale = rand(n).detach() if variant == "scale" else None
            result = layer_norm_fn(
                x,
                w,
                b,
                res,
                x1,
                w1,
                b1,
                dropout_p=p,
                rowscale=scale,
                prenorm=True,
                is_rms_norm=rms,
                return_dropout_mask=bool(p),
            )
            if parallel:
                args.extend([x1, w1, b1])
                if p:
                    *result, keep, keep1 = result
                    ref_x = (ref_x * keep + x1.double() * keep1) / (1 - p)
                else:
                    ref_x = ref_x + x1.double()
            if scale is not None:
                ref_x = ref_x * scale[:, None].double()
        ref_x = ref_x + res.double()
    u = ref_x if rms else ref_x - ref_x.mean(1, keepdim=True)
    u = u * (u.square().mean(1, keepdim=True) + 1e-6).rsqrt()
    ref = [u * w.double() + b.double()]
    if variant == "linear":
        ref = [F.linear(ref[0], mat.double(), bias.double())]
    if variant in ("parallel", "dropout", "double"):
        ref.append(u * w1.double() + b1.double())
    if variant != "plain":
        ref.append(ref_x)
    for y, expected in zip(result, ref, strict=True):
        # Match the forward store. The mixed case returns FP16 y and FP32 residual.
        if y.dtype == torch.float16:
            # Allow exactly the final cast's rounding interval on top of FP32 error.
            neighbor = torch.nextafter(y.detach(), expected.sign().to(y.dtype) * float("inf"))
            ulp = (neighbor.double() - y.detach().double()).abs()
            assert ((y.double() - expected).abs() <= ulp * 0.5 + 2e-5).all()
        else:
            torch.testing.assert_close(y.double(), expected, atol=2e-5, rtol=1e-5)
    initial = [v.detach().clone() for v in args]
    # Exercise each consumer independently, including a residual-only loss.
    all_outputs = tuple(range(len(result)))
    single = [(i,) for i in all_outputs] if len(result) > 1 else []
    for live in (all_outputs, *single, ()):
        seeds = [torch.randn_like(y) if i in live else torch.zeros_like(y) for i, y in enumerate(result)]
        copies = [v.clone() for v in seeds]
        want = torch.autograd.grad(ref, args, [s.double() for s in seeds], retain_graph=True)
        if len(live) == 1:
            i = live[0]
            got = torch.autograd.grad(result[i], args, seeds[i], retain_graph=True)
        else:
            got = torch.autograd.grad(result, args, seeds, retain_graph=True)
        if variant in ("parallel", "double"):
            assert got[0].data_ptr() == got[3].data_ptr() == got[4].data_ptr()
        elif variant in ("scale", "mixed", "dropout"):
            assert got[0].data_ptr() != got[3].data_ptr()
            if variant == "dropout":
                assert got[0].data_ptr() != got[4].data_ptr()
        if private:
            for _ in range(3):
                again = torch.autograd.grad(result, args, seeds, retain_graph=True)
                assert all(torch.equal(a, b) for a, b in zip(got, again, strict=True))
        for g, expected in zip(got, want, strict=True):
            torch.testing.assert_close(g, expected, atol=2e-5, rtol=1e-5)
        assert all(torch.equal(v, w) for v, w in zip(seeds + args, copies + initial))


@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("rows,warps", [(4, 2), (8, 8), (8, 16)])
def test_unrolled_norm_partials(rms, rows, warps, monkeypatch):
    from mamba_ssm.ops.triton.layer_norm import _norm_reverse, _norm_reverse_primal

    monkeypatch.setenv("MAMBA_DETERMINISTIC", "0")
    configs = [c for c in _norm_reverse_primal.configs if c.kwargs["BLOCK_M"] == rows and c.num_warps == warps]
    assert len(configs) == 1
    monkeypatch.setattr(_norm_reverse_primal, "configs", configs)
    reverse = _norm_reverse(("X", "W") if rms else ("X", "W", "B"), rms)
    monkeypatch.setattr(reverse, "cache", {})
    torch.manual_seed(171)
    # Multiple programs update the affine partials, with a masked tail.
    x = torch.randn(1024, 2039, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w, b = [torch.randn(x.shape[1], device="cuda", requires_grad=True) for _ in range(2)]
    y = layer_norm_fn(x, w, None if rms else b, is_rms_norm=rms, eps=1e-5)
    u = x.double()
    if not rms:
        u = u - u.mean(-1, keepdim=True)
    ref = u * (u.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w
    if not rms:
        ref = ref + b
    args = (x, w) if rms else (x, w, b)
    dy = torch.randn_like(y)
    got = torch.autograd.grad(y, args, dy)
    want = torch.autograd.grad(ref, args, dy.double())
    assert reverse.best_config == configs[0]
    for a, expected in zip(got, want, strict=True):
        rtol = 1e-2 if a.dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(a.float(), expected.float(), atol=5e-5, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_parallel_shared_argument(dtype):
    # The same tensor can occupy two argument slots. Autograd must add
    # the two identical VJPs, even if they share the generated result.
    torch.manual_seed(74)
    x = torch.randn(16, 128, device="cuda", dtype=dtype, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    w = torch.randn(128, device="cuda")
    y = layer_norm_fn(x, w, None, residual=residual, x1=x)
    seed = torch.randn_like(y)
    dx, dr = torch.autograd.grad(y, (x, residual), seed, retain_graph=True)
    torch.testing.assert_close(dx, dr * 2, rtol=0, atol=0)
    y.backward(seed)
    assert x.grad.data_ptr() != residual.grad.data_ptr()
    torch.testing.assert_close(x.grad, dx)
    torch.testing.assert_close(residual.grad, dr)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_prenorm_saved_sum(dtype):
    torch.manual_seed(71)
    x = torch.randn(33, 129, device="cuda", requires_grad=True)
    w = torch.randn(129, device="cuda", requires_grad=True)
    residual = torch.randn_like(x, dtype=dtype, requires_grad=True)
    y, summed = layer_norm_fn(x, w, None, residual=residual, prenorm=True, eps=1e-5)
    # Only the FP32 stored sum is the exact input to normalization.
    saved = [t for t in y.grad_fn.saved_tensors if t is not None]
    assert any(t.data_ptr() == summed.data_ptr() for t in saved) == (dtype == torch.float32)
    ref = F.layer_norm(x.double() + residual.double(), (129,), w.double(), eps=1e-5)
    dy = torch.randn_like(y)
    want = torch.autograd.grad(ref, (x, w, residual), dy.double())
    got = torch.autograd.grad(y, (x, w, residual), dy)
    for a, expected in zip(got, want, strict=True):
        if a.dtype == torch.float32:
            torch.testing.assert_close(a, expected, atol=2e-5, rtol=1e-5)
        else:
            torch.testing.assert_close(a, expected)
