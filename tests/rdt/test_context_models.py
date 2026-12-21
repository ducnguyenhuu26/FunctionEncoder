"""CaDM and T-MCL (adapted, n-shot track): shapes, the oracle loss and a toy fit."""
import numpy as np
import torch

from rdt.models.base import Batch, Dims
from rdt.models.context_models import CaDM, TMCL, ContextSampler, K_SLOTS, M_SEG, H_HEADS
from rdt.predictors import CONTEXT_SIZE


class _Arrays:
    """Minimal TrainArrays: tasks y = a_t * v (v = last d dims of x)."""

    def __init__(self, E=2, T=8, per=64, d=2, nx=4, m=1, seed=0):
        g = torch.Generator().manual_seed(seed)
        R = T * per
        self.x = torch.randn(E, R, nx, generator=g)
        self.u = torch.randn(E, R, m, generator=g)
        self.task = torch.arange(R).repeat(E, 1) // per
        self.a = torch.linspace(-2, 2, T)
        self.y = self.a[self.task][..., None] * self.x[..., -d:] + 0.1 * self.u
        self.xq = self.x[..., :0]
        self.lam = self.a[self.task][..., None]
        self.E, self.R = E, R

    def batch(self, idx):
        e = torch.arange(self.E)[:, None]
        return Batch(x=self.x[e, idx], xq=self.xq[e, idx], u=self.u[e, idx], y=self.y[e, idx],
                     lam=self.lam[e, idx], task=self.task[e, idx], idx=idx)


class _Panel:
    def __init__(self, arr, Q=32):
        self.x, self.u = arr.x[:, :Q], arr.u[:, :Q]
        per = arr.R // int(arr.task.max() + 1)
        T = int(arr.task.max()) + 1
        rows = torch.arange(T)[:, None] * per + 100 % per + torch.arange(K_SLOTS)[None] % per
        self.cx, self.cu, self.cy = arr.x[:, rows], arr.u[:, rows], arr.y[:, rows]
        self.y = arr.a[None, :, None, None] * self.x[:, None, :, -2:] + 0.1 * self.u[:, None]
        self.E, self.Tn = arr.E, T

    def mask(self, n):
        m = torch.zeros(self.E, self.Tn, K_SLOTS, dtype=torch.bool)
        m[..., :n] = True
        return m


def _train(model, arr, steps, B=200, lr=3e-3):
    smp = ContextSampler(arr, model.seeds)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for t in range(steps):
        g = torch.Generator().manual_seed(t)
        b = arr.batch(torch.randint(0, arr.R, (arr.E, B), generator=g))
        model.prepare(b, t, smp)
        z, _ = model.forward_train(b)
        loss = (z - b.y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


def test_slots_match_protocol():
    assert K_SLOTS == CONTEXT_SIZE


def test_sampler_same_task():
    arr = _Arrays()
    smp = ContextSampler(arr, (41, 42))
    b = arr.batch(torch.randint(0, arr.R, (2, 50)))
    cx, cu, cy, mask = smp.context(b.idx, b.task, 0)
    assert cx.shape == (2, 50, K_SLOTS, 4) and mask.shape == (2, 50, K_SLOTS)
    # every context label obeys its row's task law
    a = arr.a[b.task][..., None, None]
    assert torch.allclose(cy, a * cx[..., -2:] + 0.1 * cu, atol=1e-6)
    smp.segments(b, 0, M_SEG)
    tk = b.task[:, : (50 // M_SEG) * M_SEG].reshape(2, -1, M_SEG)
    assert (tk == tk[..., :1]).all()


def test_cadm_learns_context():
    torch.manual_seed(0)
    arr = _Arrays()
    dims = Dims(nx=4, nxq=0, m=1, d=2, k=1)
    m = CaDM(dims, (41, 42), width=64)
    _train(m, arr, 400)
    pt = _Panel(arr)
    e1 = (m.shot(pt, 1) - pt.y).square().mean()
    e20 = (m.shot(pt, 20) - pt.y).square().mean()
    assert m.shot(pt, 5).shape == pt.y.shape
    assert e20 < e1 and e20 < 0.5 * pt.y.square().mean()


def test_tmcl_oracle_and_shot():
    torch.manual_seed(0)
    arr = _Arrays()
    dims = Dims(nx=4, nxq=0, m=1, d=2, k=1)
    m = TMCL(dims, (41, 42), width=64, steps=300)
    _train(m, arr, 300)
    pt = _Panel(arr)
    out = m.shot(pt, 10)
    assert out.shape == pt.y.shape and torch.isfinite(out).all()
    assert (out - pt.y).square().mean() < 0.5 * pt.y.square().mean()
    # after warm-up the forward output equals one head per segment
    smp = ContextSampler(arr, m.seeds)
    b = arr.batch(torch.randint(0, arr.R, (2, 100)))
    m.prepare(b, 299, smp)
    assert not b.warm
    z, _ = m.forward_train(b)
    F = m.all_heads(b.x, b.u, b.z)
    f = z[..., :2].reshape(2, -1, M_SEG, 2)
    match = (F.reshape(2, -1, M_SEG, H_HEADS, 2) - f[..., None, :]).abs().amax((-1, -3)) < 1e-6
    assert match.any(-1).all()
