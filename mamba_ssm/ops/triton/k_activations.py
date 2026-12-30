# Copyright (c) 2024, Tri Dao, Albert Gu.

import torch

import triton
import triton.language as tl
import vtc

from mamba_ssm.utils.determinism import autotune_configs


@triton.autotune(
    configs=autotune_configs([
        triton.Config({'BLOCK_N': 32}),
        triton.Config({'BLOCK_N': 64}),
        triton.Config({'BLOCK_N': 128}),
        triton.Config({'BLOCK_N': 256}),
        triton.Config({'BLOCK_N': 512}),
        triton.Config({'BLOCK_N': 1024}),
    ]),
    key=['ncols'],
)
@triton.jit
def _swiglu_fwd_kernel(
    X,
    Y,
    OUT,
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_out_row,
    ncols,
    BLOCK_N: tl.constexpr,
    FLAT_WIDTH: tl.constexpr = 0,
    rows=0,
):
    if FLAT_WIDTH:
        # A block can span several packed rows. Skip the second half of
        # every completed input row when mapping an output lane back to X.
        index = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        offset = index + (index // FLAT_WIDTH) * FLAT_WIDTH
        xp = X + offset
        yp = xp + FLAT_WIDTH
        op = OUT + index
        valid = index < rows * FLAT_WIDTH
    else:
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        X += row * stride_x_row
        # In reverse, use one allocation for both disjoint sets of columns.
        if Y is None:
            Y = X + ncols
        else:
            Y += row * stride_y_row
        xp = X + cols
        yp = Y + cols
        op = OUT + row * stride_out_row + cols
        valid = cols < ncols
    x = tl.load(xp, mask=valid, other=0.).to(tl.float32)
    y = tl.load(yp, mask=valid, other=0.).to(tl.float32)
    out = x * tl.sigmoid(x) * y
    tl.store(op, out, mask=valid)


def _swiglu_fwd(xy, out=None):
    if xy.stride(-1) != 1:
        xy = xy.contiguous()
    batch_shape = xy.shape[:-1]
    xy = xy.reshape(-1, xy.shape[-1])
    x, y = xy.chunk(2, dim=-1)
    if out is None:
        out = torch.empty_like(x)
    else:
        out = out.reshape(-1, out.shape[-1])
        assert out.shape == x.shape
    assert out.stride(-1) == 1
    M, N = x.shape
    grid = lambda META: (M, triton.cdiv(N, META['BLOCK_N']))
    with torch.cuda.device(x.device.index):
        _swiglu_fwd_kernel[grid](x, y, out, x.stride(0), y.stride(0), out.stride(0), N)
    return out.reshape(*batch_shape, out.shape[-1])


_swiglu_reverse_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config({"BLOCK_N": n}, num_warps=w, num_stages=1)
        for n, w in ((64, 1), (128, 2), (128, 4), (256, 2), (256, 4), (256, 8),
                     (512, 4), (512, 8), (1024, 8))
    ]),
    key=["ncols", "FLAT_WIDTH"],
    do_bench=triton.testing.do_bench_cudagraph,
)(_swiglu_fwd_kernel.fn)


_swiglu_vjp = vtc.autodiff(
    _swiglu_reverse_primal, fast_math=True, zeroed_grad_args=("X",)
)


def _swiglu_bwd(xy, dout, dxy=None, recompute_output=False, out=None):
    batch_shape = xy.shape[:-1]
    # The primal and its adjoint use the same strides. Packed SSD slices
    # can have unrelated row strides for xy, dxy, dout and the new output.
    xy = xy.reshape(-1, xy.shape[-1]).contiguous()
    x, y = xy.chunk(2, dim=-1)
    dout = dout.reshape(-1, dout.shape[-1])
    assert dout.shape == x.shape
    if dxy is not None:
        dxy = dxy.reshape(-1, dxy.shape[-1])
        assert dxy.shape == xy.shape and dxy.stride(-1) == 1
    grad = torch.zeros_like(xy)
    if recompute_output:
        if out is None:
            out = torch.empty_like(x)
        else:
            out = out.reshape(-1, out.shape[-1])
        assert out.shape == x.shape and out.stride(-1) == 1
        # Ordinary reverse stores consume their seeds.
        seed = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype, device=out.device)
        result = vtc.Duplicated(out, seed.copy_(dout))
        stride = out.stride(0)
    else:
        result = vtc.DuplicatedNoNeed.from_seed(dout.contiguous())
        stride = x.shape[1]
    M, N = x.shape
    flat = N % 32 != 0 and stride == N and xy.numel() < 2**31
    if flat:
        grid = lambda META: (triton.cdiv(M * N, META["BLOCK_N"]),)
    else:
        grid = lambda META: (M, triton.cdiv(N, META["BLOCK_N"]))
    with torch.cuda.device(x.device.index):
        _swiglu_vjp[grid](vtc.Duplicated(xy, grad), None, result,
                          x.stride(0), y.stride(0), stride, N, FLAT_WIDTH=N if flat else 0, rows=M)
    if dxy is None:
        dxy = grad
    else:
        dxy.copy_(grad)
    if not recompute_output:
        return dxy.reshape(*batch_shape, dxy.shape[-1])
    else:
        return dxy.reshape(*batch_shape, dxy.shape[-1]), out.reshape(*batch_shape, out.shape[-1])


class SwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, xy):
        ctx.save_for_backward(xy)
        return _swiglu_fwd(xy)

    @staticmethod
    def backward(ctx, dout):
        xy, = ctx.saved_tensors
        return _swiglu_bwd(xy, dout)


swiglu = SwiGLU.apply
