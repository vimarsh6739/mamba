# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html

from functools import lru_cache

import torch
import torch.nn.functional as F

import triton
import triton.language as tl
import vtc

from mamba_ssm.utils.determinism import autotune_configs, use_deterministic_mode
from mamba_ssm.ops.triton.norm_tuning import prune_norm_tiles

from einops import rearrange


def rms_norm_ref(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, upcast=True):
    dtype = x.dtype
    N = x.shape[-1]
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = rearrange(x_group * rstd, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out *= F.silu(z)
    return out.to(dtype)


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    AFFINE_ROW_STRIDE: tl.constexpr = 0,
    AFFINE_PARTIALS: tl.constexpr = 0,
    BLOCK_M: tl.constexpr = 1,
    DETERMINISTIC: tl.constexpr = False,
):
    block = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    # One affine load per block lets the VJP combine the row contributions
    # before updating its partial. Forward still processes a single row.
    index = block % AFFINE_PARTIALS if AFFINE_PARTIALS else block
    affine_cols = cols + index * AFFINE_ROW_STRIDE + group * N
    w = tl.load(W + affine_cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + affine_cols, mask=mask).to(tl.float32)
    for i in tl.static_range(BLOCK_M):
        row = block * BLOCK_M + i
        # Compute mean and variance
        x = tl.load(X + row * stride_x_row + group * N + cols, mask=mask, other=0.).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z + row * stride_z_row + group * N + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        if not IS_RMS_NORM:
            mean = tl.sum(x, axis=0) / N
            tl.store(Mean + row, mean)
            xbar = tl.where(mask, x - mean, 0.)
            var = tl.sum(xbar * xbar, axis=0) / N
        else:
            xbar = tl.where(mask, x, 0.)
            var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd + row, rstd)
        x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z + row * stride_z_row + group * N + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        # Write output
        tl.store(Y + row * stride_y_row + group * N + cols, y, mask=mask)


def _layer_norm_fwd(x, weight, bias, eps, z=None, out=None, group_size=None, norm_before_gate=True, is_rms_norm=False):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = torch.empty((ngroups * M, ), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M, ), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    grid = (M, ngroups)
    with torch.cuda.device(x.device.index):
        _layer_norm_fwd_1pass_kernel[grid](x, out, weight, bias, z, mean, rstd,
                                           x.stride(0), out.stride(0), z.stride(0) if z is not None else 0,
                                           M, group_size, eps,
                                           BLOCK_N=BLOCK_N,
                                           NORM_BEFORE_GATE=norm_before_gate,
                                           IS_RMS_NORM=is_rms_norm,
                                           num_warps=num_warps)
    return out, mean, rstd


_gated_reverse_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config({"BLOCK_M": m}, num_warps=w, num_stages=1)
        for m, w in ((1, 1), (1, 2), (1, 4), (1, 8), (2, 1), (2, 4), (2, 8),
                     (4, 1), (4, 2), (4, 4), (4, 8), (8, 1), (8, 4), (8, 8), (8, 16))
    ]),
    key=["M", "N", "HAS_BIAS", "HAS_Z", "NORM_BEFORE_GATE", "IS_RMS_NORM",
         "AFFINE_ROW_STRIDE", "AFFINE_PARTIALS", "DETERMINISTIC"],
    prune_configs_by={"early_config_prune": prune_norm_tiles},
    do_bench=triton.testing.do_bench_cudagraph,
)(_layer_norm_fwd_1pass_kernel.fn.fn)


@lru_cache(None)
def _gated_vjp(has_bias, has_z, rms):
    # Supply the two pointer-presence heuristics explicitly for reverse.
    inputs = ("X", "W") + (("B",) if has_bias else ()) + (("Z",) if has_z else ())
    return vtc.autodiff(
        _gated_reverse_primal,
        fast_math=True, zeroed_grad_args=inputs,
        saved_output_args=("Rstd",) if rms else ("Mean", "Rstd"),
    )


def _layer_norm_bwd(dy, x, weight, bias, eps, mean, rstd, z=None, group_size=None,
                    norm_before_gate=True, is_rms_norm=False, recompute_output=False, dz=None, out=None):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    assert dy.stride(-1) == 1
    assert dy.shape == (M, N)
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # A primal and its shadow share indexing. Packed SSD can supply a
    # different stride for dz, so commit that destination after the VJP.
    x = x.contiguous()
    dx = torch.zeros_like(x)
    # Use the same bound on partial gradient rows as the handwritten
    # backward. A primal and its shadow must use identical offsets, so
    # each partial gets the same affine parameters. Deterministic mode
    # reserves a slot for every row, avoiding cross-program accumulation.
    block = triton.next_power_of_2(group_size)
    warps = min(max(block // 256, 1), 8)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    groups = triton.cdiv(sms * triton.cdiv(4, warps), ngroups)
    private = use_deterministic_mode()
    partials = M if private else min(M, groups)
    weight = weight.repeat(partials, 1)
    if bias is not None:
        bias = bias.repeat(partials, 1)
    # Widen narrow affine adjoints without narrowing double parameters.
    dw = torch.zeros_like(weight, dtype=torch.promote_types(weight.dtype, torch.float32))
    db = torch.zeros_like(bias, dtype=torch.promote_types(bias.dtype, torch.float32)) if bias is not None else None
    if dz is not None:
        assert z is not None and dz.shape == z.shape and dz.stride(-1) == 1
    if z is not None:
        z = z.contiguous()
        grad_z = torch.zeros_like(z)
    if recompute_output:
        if out is None:
            out = torch.empty_like(x)
        assert out.shape == x.shape and out.stride(-1) == 1
        seed = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype, device=out.device)
        result = vtc.Duplicated(out, seed.copy_(dy))
    else:
        result = vtc.DuplicatedNoNeed.from_seed(dy.contiguous())

    if block > 65536 // x.element_size():
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    grid = lambda meta: (M // meta["BLOCK_M"], ngroups)
    reverse = _gated_vjp(bias is not None, z is not None, is_rms_norm)
    with torch.cuda.device(x.device.index):
        reverse[grid](
            vtc.Duplicated(x, dx), result,
            vtc.Duplicated(weight.view(-1, group_size), dw.view(-1, group_size)),
            vtc.Duplicated(bias.view(-1, group_size), db.view(-1, group_size)) if bias is not None else None,
            vtc.Duplicated(z, grad_z) if z is not None else None,
            vtc.Const(mean), vtc.Const(rstd),
            x.stride(0), out.stride(0) if recompute_output else N, z.stride(0) if z is not None else 0,
            M, group_size, eps, BLOCK_N=block, HAS_BIAS=bias is not None, HAS_Z=z is not None,
            NORM_BEFORE_GATE=norm_before_gate, IS_RMS_NORM=is_rms_norm,
            AFFINE_ROW_STRIDE=N, AFFINE_PARTIALS=partials if partials < M else 0, DETERMINISTIC=private,
        )
    dw = dw.sum(0).to(weight.dtype)
    if db is not None:
        db = db.sum(0).to(bias.dtype)
    if z is not None:
        dz = grad_z if dz is None else dz.copy_(grad_z)
    return (dx, dw, db, dz) if not recompute_output else (dx, dw, db, dz, out)


class LayerNormFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True,
                is_rms_norm=False):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))
        """

        x_shape_og = x.shape
        # reshape input data into 2D tensor
        x = x.reshape(-1, x.shape[-1])
        if x.stride(-1) != 1:
            x = x.contiguous()
        if z is not None:
            assert z.shape == x_shape_og
            z = z.reshape(-1, z.shape[-1])
            if z.stride(-1) != 1:
                z = z.contiguous()
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        y, mean, rstd = _layer_norm_fwd(x, weight, bias, eps, z=z, group_size=group_size, norm_before_gate=norm_before_gate, is_rms_norm=is_rms_norm)
        ctx.save_for_backward(x, weight, bias, mean, rstd, z)
        ctx.x_shape_og = x_shape_og
        ctx.eps = eps
        ctx.group_size = group_size
        ctx.norm_before_gate = norm_before_gate
        ctx.is_rms_norm = is_rms_norm
        return y.reshape(x_shape_og)

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, mean, rstd, z = ctx.saved_tensors
        dy = dy.reshape(-1, dy.shape[-1])
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        assert dy.shape == x.shape
        dx, dw, db, dz = _layer_norm_bwd(dy, x, weight, bias, ctx.eps, mean, rstd, z, ctx.group_size,
                                         ctx.norm_before_gate, ctx.is_rms_norm)
        return dx.reshape(ctx.x_shape_og), dw, db, dz.reshape(ctx.x_shape_og) if dz is not None else None, None, None, None, None


def layernorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, is_rms_norm=False):
    return LayerNormFn.apply(x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm)


def rmsnorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True):
    return LayerNormFn.apply(x, weight, bias, z, eps, group_size, norm_before_gate, True)


class LayerNorm(torch.nn.Module):

    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """

        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.bias = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)
        torch.nn.init.zeros_(self.bias)

    def forward(self, x, z=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))
        """
        return layernorm_fn(x, self.weight, self.bias, z=z, group_size=self.group_size, eps=self.eps,
                            norm_before_gate=self.norm_before_gate)


class RMSNorm(torch.nn.Module):

    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward(self, x, z=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))
        """
        return rmsnorm_fn(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                          norm_before_gate=self.norm_before_gate)
