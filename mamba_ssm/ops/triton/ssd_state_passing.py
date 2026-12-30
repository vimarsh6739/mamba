# Copyright (c) 2024, Tri Dao, Albert Gu.

"""We want triton==2.1.0 or 2.2.0 for this
"""

import torch
import torch.nn.functional as F

import triton
import triton.language as tl
import vtc

from einops import rearrange

from mamba_ssm.utils.determinism import autotune_configs, use_deterministic_mode


@triton.autotune(
    configs=autotune_configs([
        triton.Config({'BLOCK_SIZE': 64}),
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
        triton.Config({'BLOCK_SIZE': 2048}),
    ]),
    key=['dim'],
)
@triton.jit
def _state_passing_fwd_kernel(
    # Pointers to matrices
    states_ptr, out_ptr, final_states_ptr, dA_cs_ptr, initstates_ptr, seq_idx_ptr,
    # Matrix dimensions
    dim, nchunks: tl.constexpr, seqlen, chunk_size,
    # Strides
    stride_states_batch, stride_states_chunk, stride_states_head, stride_states_dim,
    stride_out_batch, stride_out_chunk, stride_out_head, stride_out_dim,
    stride_final_states_batch, stride_final_states_head, stride_final_states_dim,
    stride_dA_cs_batch, stride_dA_cs_chunk, stride_dA_cs_head,
    stride_initstates_batch, stride_initstates_head, stride_initstates_dim,
    stride_seq_idx_batch, stride_seq_idx_seqlen,
    # Meta-parameters
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PRIVATE_DECAY: tl.constexpr = False,
    history_ptr=None, SAVE_HISTORY: tl.constexpr = False,
):
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)
    pid_m = tl.program_id(axis=0)
    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    if PRIVATE_DECAY:
        dA_cs_ptr += pid_m * tl.num_programs(1) * stride_dA_cs_batch
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
    final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
    if HAS_INITSTATES:
        initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim
    final_states_ptrs = final_states_ptr + offs_m * stride_final_states_dim

    if not HAS_INITSTATES:
        states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
    else:
        initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
        states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    tl.store(out_ptrs, states, mask=offs_m < dim)
    out_ptrs += stride_out_chunk
    seq_idx = 0
    for c in range(nchunks):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        scale = tl.exp(dA_cs)
        if HAS_SEQ_IDX:
            seq_idx_new = tl.load(seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen)
            scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
            seq_idx = seq_idx_new
        # out[:, c] is the entering state, before multiplying by scale.
        if history_ptr is not None:
            hist = history_ptr + pid_b * stride_out_batch + pid_h * stride_out_head
            offset = c.to(tl.int64) * stride_out_chunk + offs_m * stride_out_dim
            if SAVE_HISTORY:
                tl.store(hist + offset, states, mask=offs_m < dim)
            else:
                h = tl.load(hist + offset, mask=offs_m < dim, other=0.)
                states = vtc.saved_value(states, h.to(tl.float32))
        states = scale * states + new_states
        if c < nchunks - 1:
            tl.store(out_ptrs, states, mask=offs_m < dim)
        else:
            tl.store(final_states_ptrs, states, mask=offs_m < dim)
        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk
        out_ptrs += stride_out_chunk


# A small feature tile gives short sequences enough independent work.
# Wider tiles amortize the decay reduction for larger hidden states.
_state_reverse_primal = triton.autotune(
    configs=autotune_configs([
        triton.Config({"BLOCK_SIZE": n}, num_warps=w, num_stages=s)
        for n, w, s in ((32, 1, 2), (64, 1, 1), (128, 2, 1),
                        (256, 4, 1), (512, 4, 1), (1024, 8, 1))
    ]),
    key=["dim", "nchunks", "HAS_INITSTATES", "HAS_SEQ_IDX", "PRIVATE_DECAY"],
    do_bench=triton.testing.do_bench_cudagraph,
)(_state_passing_fwd_kernel.fn)


_state_reverse = vtc.autodiff(
    _state_reverse_primal, fast_math=True, zeroed_grad_args=("states_ptr", "dA_cs_ptr"),
)
_state_reverse_init = vtc.autodiff(
    _state_reverse_primal, fast_math=True, zeroed_grad_args=("states_ptr", "dA_cs_ptr", "initstates_ptr"),
)


def _state_passing_fwd(states, dA_chunk_cumsum, initial_states=None, seq_idx=None, chunk_size=None,
                       out_dtype=None, history=None):
    batch, nchunks, nheads, dim = states.shape
    assert dA_chunk_cumsum.shape == (batch, nheads, nchunks)
    if initial_states is not None:
        assert initial_states.shape == (batch, nheads, dim)
    if seq_idx is not None:
        assert chunk_size is not None
        seqlen = seq_idx.shape[-1]
        assert seq_idx.shape == (batch, seqlen)
    out_dtype = states.dtype if out_dtype is None else out_dtype
    out = torch.empty((batch, nchunks, nheads, dim), device=states.device, dtype=out_dtype)
    if history is not None:
        assert history.shape == out.shape and history.is_contiguous() and history.dtype == torch.float32
        assert history.device == out.device
    final_states = torch.empty((batch, nheads, dim), device=states.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(dim, META['BLOCK_SIZE']), batch, nheads)
    with torch.cuda.device(states.device.index):
        _state_passing_fwd_kernel[grid](
            states, out, final_states, dA_chunk_cumsum, initial_states, seq_idx,
            dim, nchunks, seqlen if seq_idx is not None else 0, chunk_size if seq_idx is not None else 0,
            states.stride(0), states.stride(1), states.stride(2), states.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            final_states.stride(0), final_states.stride(1), final_states.stride(2),
            dA_chunk_cumsum.stride(0), dA_chunk_cumsum.stride(2), dA_chunk_cumsum.stride(1),
            *((initial_states.stride(0), initial_states.stride(1), initial_states.stride(2))
              if initial_states is not None else (0, 0, 0)),
            *((seq_idx.stride(0), seq_idx.stride(1)) if seq_idx is not None else (0, 0)),
            HAS_INITSTATES=initial_states is not None,
            HAS_SEQ_IDX=seq_idx is not None, history_ptr=history, SAVE_HISTORY=history is not None,
        )
    return out, final_states


def _state_passing_vjp(states, dA_chunk_cumsum, dout, dfinal_states=None,
                       initial_states=None, seq_idx=None, chunk_size=None, history=None):
    """Pull back both outputs from the original (unshifted) chunk inputs."""
    batch, nchunks, nheads, dim = states.shape
    states, dA, dout = states.contiguous(), dA_chunk_cumsum.contiguous(), dout.contiguous()
    assert dA.shape == (batch, nheads, nchunks) and dout.shape == states.shape
    if history is not None:
        assert history.shape == states.shape and history.is_contiguous()
        # The recurrence is in FP32. A rounded FP16 or BF16 output
        # cannot substitute for the state used in the forward.
        if history.dtype not in (torch.float32, torch.float64):
            history = None
    if dfinal_states is None:
        dfinal_states = states.new_zeros((batch, nheads, dim), dtype=torch.float32)
    else:
        dfinal_states = dfinal_states.float().contiguous()
    assert dfinal_states.shape == (batch, nheads, dim)
    dstates = torch.zeros_like(states)
    # Feature blocks share the same decay. In deterministic mode give
    # each block its own accumulator, then sum in feature-block order.
    private = use_deterministic_mode()
    if private:
        block = min(cfg.kwargs["BLOCK_SIZE"] for cfg in _state_reverse_primal.configs)
        tiles = triton.cdiv(dim, block)
        dA = dA.repeat(tiles, 1, 1)
    ddA = torch.zeros_like(dA, dtype=torch.promote_types(dA.dtype, torch.float32))
    init = dinit = None
    if initial_states is not None:
        init = initial_states.contiguous()
        assert init.shape == (batch, nheads, dim)
        dinit = torch.zeros_like(init)
    if seq_idx is not None:
        assert chunk_size is not None and seq_idx.shape[0] == batch
    reverse = _state_reverse_init if init is not None else _state_reverse
    grid = lambda meta: (triton.cdiv(dim, meta["BLOCK_SIZE"]), batch, nheads)
    with torch.cuda.device(states.device.index):
        reverse[grid](
            vtc.Duplicated(states, dstates), vtc.DuplicatedNoNeed.from_seed(dout),
            vtc.DuplicatedNoNeed.from_seed(dfinal_states), vtc.Duplicated(dA, ddA),
            vtc.Duplicated(init, dinit) if init is not None else None, vtc.Const(seq_idx),
            dim, nchunks, seq_idx.shape[1] if seq_idx is not None else 0, chunk_size or 0,
            *states.stride(), *dout.stride(), *dfinal_states.stride(),
            dA.stride(0), dA.stride(2), dA.stride(1),
            *(init.stride() if init is not None else (0, 0, 0)),
            *(seq_idx.stride() if seq_idx is not None else (0, 0)),
            HAS_INITSTATES=init is not None, HAS_SEQ_IDX=seq_idx is not None, PRIVATE_DECAY=private,
            history_ptr=vtc.Const(history),
        )
    if private:
        ddA = ddA.view(tiles, batch, nheads, nchunks).sum(0)
    return dstates, ddA.to(dA.dtype), dinit


class StatePassingFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, states, dA_chunk_cumsum, initial_states=None):
        batch, nchunks, nheads, dim = states.shape
        assert dA_chunk_cumsum.shape == (batch, nheads, nchunks)
        if states.stride(-1) != 1:
            states = states.contiguous()
        # Save the entering FP32 state in the forward launch when the
        # public output is rounded. This avoids replaying the recurrence
        # to fill an equally wide tape in the reverse kernel.
        history = None
        if states.dtype in (torch.float16, torch.bfloat16) and any(ctx.needs_input_grad):
            history = torch.empty(states.shape, dtype=torch.float32, device=states.device)
        out, final_states = _state_passing_fwd(states, dA_chunk_cumsum, initial_states, history=history)
        if out.dtype in (torch.float32, torch.float64):
            history = out
        ctx.save_for_backward(states, dA_chunk_cumsum, initial_states, history)
        return out, final_states

    @staticmethod
    def backward(ctx, dout, dfinal_states):
        states, dA, initial_states, history = ctx.saved_tensors
        return _state_passing_vjp(states, dA, dout, dfinal_states, initial_states, history=history)


def state_passing(states, dA_chunk_cumsum, initial_states=None):
    """
    Argument:
        states: (batch, nchunks, nheads, dim)
        dA_chunk_cumsum: (batch, nheads, nchunks)
        initial_states: (batch, nheads, dim)
    Return:
        out: (batch, nchunks, nheads, dim)
        final_states: (batch, nheads, dim)
    """
    return StatePassingFn.apply(states, dA_chunk_cumsum, initial_states)


def state_passing_ref(states, dA_chunk_cumsum, initial_states=None):
    """
    Argument:
        states: (batch, nchunks, nheads, dim)
        dA_chunk_cumsum: (batch, nheads, nchunks)
        initial_states: (batch, nheads, dim)
    Return:
        out: (batch, nchunks, nheads, dim)
        final_states: (batch, nheads, dim)
    """
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, 0])
    states = torch.cat([rearrange(initial_states, "b h d -> b 1 h d"), states], dim=1)
    dA_chunk_cumsum = F.pad(dA_chunk_cumsum, (1, 0))
    dA_chunk_cumsum = torch.cumsum(dA_chunk_cumsum, dim=-1)
    nchunks = dA_chunk_cumsum.shape[-1]
    # (batch, nheads, nchunks, nchunks)
    dt_chunk_segment_sum = dA_chunk_cumsum[:, :, :, None] - dA_chunk_cumsum[:, :, None, :]
    # (batch, nheads, nchunks, nchunks)
    decay_chunk = torch.exp(dt_chunk_segment_sum)
    causal_mask = torch.tril(torch.ones(nchunks, nchunks, device=states.device, dtype=bool), diagonal=0)
    decay_chunk = decay_chunk.masked_fill(~causal_mask, 0)
    out = torch.einsum("bhzc,bchd->bzhd", decay_chunk.to(dtype=states.dtype), states)
    return out[:, :-1], out[:, -1]
