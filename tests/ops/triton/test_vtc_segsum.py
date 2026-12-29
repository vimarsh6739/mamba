import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.mamba3 import mamba3_mimo_utils as ops


def reference(x, c):
    length = x.shape[-1]
    t = F.pad(x, (0, -length % c)).unflatten(-1, (-1, c))
    prefix = t.cumsum(-1)
    suffix = F.pad(t.flip(-1).cumsum(-1).flip(-1)[..., 1:], (0, 1))
    matrix = t.unsqueeze(-1).expand(*t.shape, c).tril(-1).cumsum(-2)
    return (
        prefix.flatten(-2)[..., :length].clamp_max(0),
        suffix.flatten(-2)[..., :length].clamp_max(0),
        matrix.clamp_max(0),
    )


def verify(x, logs, refs, reverse, leaf, consumer):
    for val, ref in zip(logs, refs, strict=True):
        torch.testing.assert_close(val.double(), ref, atol=2e-6, rtol=2e-6)
    if consumer:
        refs = (refs[0].exp(), refs[1].exp(), refs[2].exp().transpose(-1, -2))
    original = [v.clone() for v in (x, *logs)]
    for make in [torch.randn_like, torch.zeros_like]:
        seeds = tuple(make(v) for v in logs)
        copies = [v.clone() for v in seeds]
        (want,) = torch.autograd.grad(refs, leaf, [v.double() for v in seeds], retain_graph=True)
        actual = reverse(*seeds)
        torch.testing.assert_close(actual.double(), want, atol=8e-6, rtol=4e-6)
        for after, before in zip((x, *logs, *seeds), original + copies, strict=True):
            assert torch.equal(after, before)


@pytest.mark.parametrize("consumer", [True, False])
def test_segsum(consumer):
    torch.manual_seed(73)
    c = 32
    # The fused API consumes valid non-positive SSM log increments.
    # Test the raw log outputs separately on both sides of the clip.
    x = -torch.rand(2, 3, 64, device="cuda") * 0.1 if consumer else torch.randn(2, 3, 59, device="cuda") * 0.1
    leaf = x.double().requires_grad_()
    refs = reference(leaf, c)
    logs = ops.compute_dacs_segsum_triton(x, c)

    def reverse(prefix, suffix, seg):
        if consumer:
            return ops.bwd_dadt_fused_triton(seg, logs[2], prefix, suffix, logs[0], logs[1], c)
        return ops._dacs_vjp(x, (prefix, suffix, seg), c)

    verify(x, logs, refs, reverse, leaf, consumer)
