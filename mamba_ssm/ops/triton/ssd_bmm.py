# Copyright (c) 2024, Tri Dao, Albert Gu.

"""We want triton==2.1.0 or 2.2.0 for this
"""

import math
import torch

import triton
import triton.language as tl
import vtc

from mamba_ssm.utils.determinism import (
    autotune_configs, use_deterministic_mode, tile_bounds, repeat_input, reduce_copies,
)


def init_to_zero(names):
    return lambda nargs: [nargs[name].zero_() for name in names if nargs[name] is not None]


@triton.autotune(
    configs=autotune_configs([
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32}, num_stages=4, num_warps=2),
    ]),
    key=['chunk_size', 'K', 'IS_CAUSAL'],
)
@triton.jit
def _bmm_chunk_fwd_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, out_ptr, seq_idx_ptr,
    # Matrix dimensions
    seqlen, chunk_size: tl.constexpr, K: tl.constexpr, ngroups,
    stride_a_batch, stride_a_seqlen, stride_a_head, stride_ak,
    stride_b_batch, stride_b_seqlen, stride_b_head, stride_bk,
    stride_out_batch, stride_out_chunk, stride_out_head, stride_outm, stride_outn,
    stride_seq_idx_batch, stride_seq_idx_seqlen,
    # Meta-parameters
    IS_CAUSAL: tl.constexpr,
    dot_dtype: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    PRIVATE: tl.constexpr = False,
    SPLIT_K: tl.constexpr = False,
):
    pid_b = tl.program_id(axis=1)
    pid_ch = tl.program_id(axis=2)
    pid_c = pid_ch // ngroups
    pid_h = pid_ch - pid_c * ngroups
    num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
    if SPLIT_K:
        tl.static_assert(not IS_CAUSAL and not HAS_SEQ_IDX and not PRIVATE)
        pid_m = 0
        pid_n = tl.program_id(0) // tl.cdiv(K, BLOCK_SIZE_K)
        pid_k = tl.program_id(0) % tl.cdiv(K, BLOCK_SIZE_K)
    else:
        pid_m = tl.program_id(axis=0) // num_pid_n
        pid_n = tl.program_id(axis=0) % num_pid_n
    if IS_CAUSAL:
        if pid_n * BLOCK_SIZE_N >= (pid_m + 1) * BLOCK_SIZE_M:
            return
    if PRIVATE:
        a_ptr += pid_n * tl.num_programs(1) * stride_a_batch
        b_ptr += pid_m * tl.num_programs(1) * stride_b_batch
    a_ptr += pid_b * stride_a_batch + pid_c * chunk_size * stride_a_seqlen + pid_h * stride_a_head
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_h * stride_b_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
    if SPLIT_K:
        # A second schedule of the same product, differentiated only. Each
        # program reads one B tile and uses it for every M tile. Its VJP
        # can accumulate dB locally across the loop and store it once.
        offs_k += pid_k * BLOCK_SIZE_K
        b_idx = offs_n[None, :] * stride_b_seqlen + offs_k[:, None] * stride_bk
        valid_b = (offs_n[None, :] < chunk_size_limit) & (offs_k[:, None] < K)
        right = tl.load(b_ptr + b_idx, mask=valid_b, other=0.0).to(dot_dtype)
        out_ptr += pid_b * stride_out_batch + pid_c * stride_out_chunk + pid_h * stride_out_head
        for m in range(0, chunk_size, BLOCK_SIZE_M):
            rows = m + offs_m
            a_idx = rows[:, None] * stride_a_seqlen + offs_k[None, :] * stride_ak
            valid_a = (rows[:, None] < chunk_size_limit) & (offs_k[None, :] < K)
            left = tl.load(a_ptr + a_idx, mask=valid_a, other=0.0).to(dot_dtype)
            tile = tl.dot(left, right).to(out_ptr.dtype.element_ty)
            offsets = rows[:, None] * stride_outm + offs_n[None, :] * stride_outn
            valid = (rows[:, None] < chunk_size) & (offs_n[None, :] < chunk_size)
            tl.atomic_add(out_ptr + offsets, tile, mask=valid, sem="relaxed")
        return
    a_ptrs = a_ptr + (offs_m[:, None] * stride_a_seqlen + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_b_seqlen)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < chunk_size_limit) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0).to(dot_dtype)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < chunk_size_limit), other=0.0).to(dot_dtype)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if HAS_SEQ_IDX:
        chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=offs_m < chunk_size_limit, other=-1)
        seq_idx_n = tl.load(seq_idx_ptr + offs_n * stride_seq_idx_seqlen, mask=offs_n < chunk_size_limit, other=-2)
        acc = tl.where(seq_idx_m[:, None] == seq_idx_n[None, :], acc, 0.0)
    out = acc.to(out_ptr.dtype.element_ty)

    out_ptr += pid_b * stride_out_batch + pid_c * stride_out_chunk + pid_h * stride_out_head
    out_ptrs = out_ptr + (stride_outm * offs_m[:, None] + offs_n[None, :] * stride_outn)
    tl.store(out_ptrs, out, mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size))


# The VJP holds a seed tile and up to two dot products live. Large forward
# tiles spill in reverse, especially with FP32 operands. Tune the same JIT
# body independently. The chunk size and K are already autotune keys.
# Specializing them lets a tile cover the whole reduction without a loop
# or atomics on the uniquely owned factor.
_bmm_reverse_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config(dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k),
                      num_warps=w, num_stages=s)
        for m, n, k, w, s in (
            (16, 16, 16, 1, 3),
            (16, 16, 32, 2, 1),
            (16, 16, 32, 4, 1),
            (16, 32, 32, 4, 1),
            (32, 32, 16, 4, 2),
            (32, 32, 32, 4, 1),
            (32, 32, 64, 4, 1),
            (32, 64, 64, 4, 1),
            (64, 32, 32, 8, 1),
            (64, 32, 64, 8, 1),
            (64, 64, 32, 4, 1),
            (64, 64, 64, 4, 1),
            (128, 32, 64, 4, 1),
        )
    ]),
    key=["seqlen", "chunk_size", "K", "ngroups", "IS_CAUSAL", "HAS_SEQ_IDX", "PRIVATE"],
    do_bench=triton.testing.do_bench_cudagraph,
)(_bmm_chunk_fwd_kernel.fn)


_bmm_reverse = vtc.autodiff(
    _bmm_reverse_primal, fast_math=True, zeroed_grad_args=("a_ptr", "b_ptr"),
)
_bmm_reverse_b = vtc.autodiff(
    _bmm_reverse_primal, fast_math=True, zeroed_grad_args=("b_ptr",),
)
_bmm_accumulate_b = vtc.autodiff(_bmm_reverse_primal, fast_math=True)


# With one tile over M each (N, K) element of dB has one writer. Every
# trial can finish its FP32 dot before casting into the final buffer.
_bmm_full_m_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config(dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=n, BLOCK_SIZE_K=64),
                      num_warps=w, num_stages=1)
        for n, w in ((16, 4), (16, 8), (32, 4), (32, 8), (64, 8))
    ]),
    key=["seqlen", "chunk_size", "K", "ngroups", "IS_CAUSAL", "HAS_SEQ_IDX", "PRIVATE"],
    do_bench=triton.testing.do_bench_cudagraph,
)(_bmm_chunk_fwd_kernel.fn)
_bmm_store_b = vtc.autodiff(
    _bmm_full_m_primal, fast_math=True, zeroed_grad_args=("b_ptr",),
)


# With a 256-row chunk, a whole M tile is expensive to hold in registers.
# Splitting K supplies parallelism even when there is just one group.
_bmm_split_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config(dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k),
                      num_warps=w, num_stages=s)
        for m, n, k, w, s in (
            (32, 32, 32, 1, 3),
            (32, 32, 64, 4, 3),
            (32, 64, 32, 4, 3),
            (32, 64, 64, 4, 3),
            (32, 64, 64, 8, 3),
            (32, 128, 32, 4, 3),
            (64, 64, 32, 4, 3),
            (64, 128, 32, 4, 3),
        )
    ]),
    key=["seqlen", "chunk_size", "K", "ngroups"],
    do_bench=triton.testing.do_bench_cudagraph,
)(_bmm_chunk_fwd_kernel.fn)
_bmm_split = vtc.autodiff(
    _bmm_split_primal, fast_math=True, zeroed_grad_args=("a_ptr", "b_ptr"),
)
_bmm_split_b = vtc.autodiff(
    _bmm_split_primal, fast_math=True, zeroed_grad_args=("b_ptr",),
)


def _bmm_chunk_fwd(a, b, chunk_size, seq_idx=None, causal=False, output_dtype=None):
    """
    Argument:
        a: (batch, seqlen, k) or (batch, seqlen, ngroups, k)
        b: (batch, seqlen, k) or (batch, seqlen, ngroups, k)
        seq_idx: (batch, seqlen) or None. out[i, j] for seq_idx[i] != seq_idx[j] will be zeroed out.
        causal: if True, then out[i, j] for i > j will be arbitrary, only out[i, j] for i <= j are
            guaranteed to be correct.
    Return:
        out: (batch, nchunks, chunk_size, chunk_size) or (batch, nchunks, ngroups, chunk_size, chunk_size)
    """
    # Check constraints.
    has_groups = a.dim() == 4
    if not has_groups:
        batch, seqlen, k = a.shape
    else:
        batch, seqlen, ngroups, k = a.shape
    assert b.shape == a.shape
    if seq_idx is not None:
        assert seq_idx.shape == (batch, seqlen)
    if a.stride(-1) != 1 and a.stride(1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1 and b.stride(1) != 1:
        b = b.contiguous()
    nchunks = math.ceil(seqlen / chunk_size)
    # Allocates output.
    out_dtype = a.dtype if output_dtype is None else output_dtype
    out = torch.empty((batch, nchunks, chunk_size, chunk_size) if not has_groups else (batch, nchunks, ngroups, chunk_size, chunk_size),
                      device=a.device, dtype=out_dtype)
    dot_dtype = (tl.bfloat16 if a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16 else
                 (tl.float16 if a.dtype == torch.float16 or b.dtype == torch.float16 else tl.float32))
    grid = lambda META: (triton.cdiv(chunk_size, META['BLOCK_SIZE_M']) * triton.cdiv(chunk_size, META['BLOCK_SIZE_N']),
                    batch, nchunks if not has_groups else nchunks * ngroups)
    with torch.cuda.device(a.device.index):
        _bmm_chunk_fwd_kernel[grid](
            a, b, out, seq_idx,
            seqlen, chunk_size, k, ngroups if has_groups else 1,
            a.stride(0), a.stride(1), 0 if not has_groups else a.stride(2), a.stride(-1),
            b.stride(0), b.stride(1), 0 if not has_groups else b.stride(2), b.stride(-1),
            out.stride(0), out.stride(1), 0 if not has_groups else out.stride(2), out.stride(-2), out.stride(-1),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            causal,
            dot_dtype,
            HAS_SEQ_IDX=seq_idx is not None,
        )
    return out


def _bmm_chunk_bwd(a, dout, residual=None, out=None):
    """
    Argument:
        a: (batch, seqlen, k) or (batch, seqlen, ngroups, k)
        dout: (batch, nchunks, chunk_size, chunk_size) or (batch, nchunks, ngroups, chunk_size, chunk_size)
        residual: (batch, seqlen, k) or (batch, seqlen, ngroups, k)
    Return:
        out: (batch, seqlen, k) or (batch, seqlen, ngroups, k)

    If there was seq_idx in the fwd pass, then dout[i, j] for seq_idx[i] != seq_idx[j] should already be
    zeroed out before calling this function.
    """
    # SSD calls once per factor, with the other factor as its only input.
    # The product is linear in b, so its VJP is independent of b's value.
    # Keep its stand-in disjoint from a so VTC can reload a in reverse.
    _, db = _bmm_chunk_vjp(a, torch.zeros_like(a), dout, only_b=True, residual=residual,
                           final_cast=out is None or out.dtype == a.dtype)
    if out is not None:
        assert out.shape == a.shape and (out.stride(-1) == 1 or out.stride(1) == 1)
        return out.copy_(db)
    return db.to(a.dtype)


def _bmm_chunk_vjp(a, b, dout, seq_idx=None, causal=False, *, only_b=False, residual=None,
                   grads_in_fp32=False, final_cast=False):
    """Differentiate the original chunk product for one or both factors."""
    assert a.shape == b.shape and a.ndim in (3, 4)
    batch, seqlen, *groups, k = a.shape
    ngroups = groups[0] if groups else 1
    nchunks, chunk_size = dout.shape[1], dout.shape[-1]
    assert nchunks == math.ceil(seqlen / chunk_size)
    assert dout.shape == (batch, nchunks, *groups, chunk_size, chunk_size)
    if seq_idx is not None:
        assert seq_idx.shape == (batch, seqlen)
    a, b, dout = a.contiguous(), b.contiguous(), dout.contiguous()
    # A and B can be different contiguous views in one packed allocation.
    if a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr():
        b = b.clone()
    private = use_deterministic_mode()
    if private:
        m, n = tile_bounds(_bmm_reverse_primal, chunk_size, chunk_size)
        a, b = repeat_input(a, n), repeat_input(b, m)
    da = None if only_b else torch.zeros_like(a, dtype=torch.promote_types(a.dtype, torch.float32))
    split = (not private and not causal and seq_idx is None and residual is None
             and 128 < chunk_size <= 256 and 64 < k <= 128
             and a.dtype == b.dtype == dout.dtype
             and a.dtype in (torch.float16, torch.bfloat16, torch.float32))
    # Keep partial sums, residual updates and wider destinations in FP32.
    # Small chunks benefit from parallelizing the reduction over M.
    store_b = (only_b and final_cast and not grads_in_fp32 and not private and residual is None
               and b.dtype in (torch.float16, torch.bfloat16) and b.dtype == a.dtype == dout.dtype
               and (split or (64 < chunk_size <= 128 and k <= 64)))
    db = torch.zeros_like(b, dtype=b.dtype if store_b else torch.promote_types(b.dtype, torch.float32))
    if split:
        reverse = _bmm_split_b if only_b else _bmm_split
    elif store_b:
        reverse = _bmm_store_b
    elif residual is None:
        reverse = _bmm_reverse_b if only_b else _bmm_reverse
    else:
        assert only_b and residual.shape == b[:batch].shape
        # Include the supplied residual just once, even for a tiled sum.
        db[:batch].copy_(residual)
        reverse = _bmm_accumulate_b
    types = (a.dtype, dout.dtype if only_b else b.dtype)
    dot_dtype = (tl.bfloat16 if torch.bfloat16 in types else
                 (tl.float16 if torch.float16 in types else tl.float32))
    grid = lambda meta: ((triton.cdiv(k, meta["BLOCK_SIZE_K"]) if split
                          else triton.cdiv(chunk_size, meta["BLOCK_SIZE_M"])) *
                         triton.cdiv(chunk_size, meta["BLOCK_SIZE_N"]), batch, nchunks * ngroups)
    with torch.cuda.device(a.device.index):
        reverse[grid](
            vtc.Const(a) if only_b else vtc.Duplicated(a, da), vtc.Duplicated(b, db),
            vtc.DuplicatedNoNeed.from_seed(dout), vtc.Const(seq_idx),
            seqlen, chunk_size, k, ngroups,
            a.stride(0), a.stride(1), a.stride(2) if groups else 0, a.stride(-1),
            b.stride(0), b.stride(1), b.stride(2) if groups else 0, b.stride(-1),
            dout.stride(0), dout.stride(1), dout.stride(2) if groups else 0,
            dout.stride(-2), dout.stride(-1),
            *(seq_idx.stride() if seq_idx is not None else (0, 0)),
            causal, dot_dtype, HAS_SEQ_IDX=seq_idx is not None, PRIVATE=private, SPLIT_K=split,
        )
    if private:
        db = reduce_copies(db, m)
        if not only_b:
            da = reduce_copies(da, n)
    if only_b:
        return None, db
    if grads_in_fp32:
        return da.float(), db.float()
    return da.to(a.dtype), db.to(b.dtype)
