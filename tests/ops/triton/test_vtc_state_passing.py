import pytest
import torch

from mamba_ssm.ops.triton.ssd_state_passing import (
    _state_passing_fwd,
    _state_passing_vjp,
    state_passing,
)


@pytest.mark.parametrize(
    "initial,packed,private",
    [
        (True, False, False),
        (False, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_state_passing(initial, packed, private, dtype, monkeypatch):
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "1" if private else "0")
    torch.manual_seed(39)
    b, n, h, d = 2, 5, 3, 4099 if private else 129
    values = [
        torch.randn(b, n, h, d, device="cuda").to(dtype),
        -torch.rand(b, h, n, 3, device="cuda").to(dtype)[..., 1],
    ]
    if initial:
        values.append(torch.randn(b, h, d, device="cuda").to(dtype))
    for x in values:
        x.requires_grad_()
    orig = [x.detach().clone() for x in values]
    states, log_decay, *init = values
    inputs = [v.detach().double().requires_grad_() for v in values]
    chunks, logs, *start = inputs
    cu = (torch.arange(71, device="cuda") // 23).int().expand(b, -1).contiguous()
    if packed:
        result = _state_passing_fwd(states, log_decay, init[0], seq_idx=cu, chunk_size=16)
    else:
        result = state_passing(*values)
    prev = start[0] if start else torch.zeros_like(chunks[:, 0])
    history = []
    last_id = 0
    for i in range(n):
        history.append(prev)
        scale = logs[:, :, i].exp()
        if packed:
            ids = cu[:, min((i + 1) * 16, 71) - 1]
            scale = scale * (ids == last_id)[:, None]
            last_id = ids
        prev = chunks[:, i] + scale[..., None] * prev
    ref = (torch.stack(history, 1), prev)
    for got, want in zip(result, ref):
        torch.testing.assert_close(got.double(), want, rtol=2e-6, atol=2e-6)
    for live in ((0, 1), (0,), (1,), ()):
        seeds = [torch.randn_like(v) if i in live else torch.zeros_like(v) for i, v in enumerate(result)]
        before = [v.clone() for v in seeds]
        want = torch.autograd.grad(ref, inputs, [g.double() for g in seeds], retain_graph=True)
        if packed:
            final_seed = seeds[1] if 1 in live else None
            got = _state_passing_vjp(states, log_decay, seeds[0], final_seed, init[0], cu, 16, history=result[0])
        elif len(live) == 1:
            # Consumers often discard the history or the terminal state.
            i = live[0]
            got = torch.autograd.grad(result[i], values, seeds[i], retain_graph=True)
        else:
            got = torch.autograd.grad(result, values, seeds, retain_graph=True)
        if private:
            for _ in range(3):
                repeat = torch.autograd.grad(result, values, seeds, retain_graph=True)
                assert all(torch.equal(a, b) for a, b in zip(got, repeat, strict=True))
        for g, expected in zip(got, want, strict=True):
            assert g.dtype == dtype
            torch.testing.assert_close(g.double(), expected, rtol=1e-5, atol=1e-5)
        assert all(torch.equal(a, b) for a, b in zip(orig + before, values + seeds))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_state_history_precision(dtype, monkeypatch):
    # The history output may be narrower than the FP32 recurrence in SSD.
    # Check the exact one-lane derivative, including the rounded case.
    monkeypatch.setenv("MAMBA_DETERMINISTIC", "0")
    states = torch.full((1, 3, 1, 1), 1.0003, device="cuda")
    logs = torch.zeros((1, 1, 3), device="cuda")
    history, final = _state_passing_fwd(states, logs, out_dtype=dtype)
    before = history.clone()
    result = _state_passing_vjp(states, logs, torch.zeros_like(history), torch.ones_like(final), history=history)
    expected = torch.tensor([[[0., 1.0003, 2.0006]]], device="cuda")
    torch.testing.assert_close(result[1], expected, atol=0., rtol=0.)
    assert torch.equal(history, before)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_narrow_state_saves_entering_fp32_value(dtype):
    # Both public histories round 1 + 2**-12 to 1. The terminal seed
    # needs the unrounded value when differentiating the last decay.
    states = torch.tensor([1., 2.**-12, 0.], device="cuda", dtype=dtype).view(1, 3, 1, 1)
    states = states.expand(2, 3, 2, 37).contiguous().requires_grad_()
    logs = torch.zeros(2, 2, 3, device="cuda", requires_grad=True)
    out, final = state_passing(states, logs)
    assert out.dtype == dtype and final.dtype == torch.float32
    assert torch.all(out[:, 2] == 1.)
    ds, da = torch.autograd.grad(final.sum(), (states, logs))
    expected = torch.tensor([0., 37., 37. * (1. + 2.**-12)], device="cuda")
    torch.testing.assert_close(da, expected.expand_as(da), rtol=0., atol=0.)
    torch.testing.assert_close(ds, torch.ones_like(ds), rtol=0., atol=0.)
