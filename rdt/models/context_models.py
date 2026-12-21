"""Context-encoder baselines for the unknown-descriptor (n-shot) track: CaDM and T-MCL.

Both are *adapted* (tables mark them with a dagger): the originals learn from trajectories
for model-based RL; here every task is a set of i.i.d. transitions (x, u) -> y with y the
one-step acceleration, and the context is the n support transitions of the task.

CaDM  (Lee, Seo, Lee, Lee, Shin. ICML 2020, arXiv 2005.06800; Sec. 4 and App. A.3)
  context encoder g: MLP, 3 hidden layers, 10-dim output, input = K past (delta s, a);
  forward model f(s' | s, a, z) and backward model b(s | s', a, z), loss forward + beta backward.
  Here: delta s ~ dt (v, y), so a slot is (v, y, u) with v the velocity block of x; K = 20 slots
  (the largest shot count) with a 0/1 mask for n < 20; backward model predicts v from
  (x without v, u, y, z); M = 1 (i.i.d. transitions, no future segment); fixed-variance Gaussian
  = MSE (their Vanilla DM); beta = 0.5 (their grid {0.25, 0.5, 1.0}).

T-MCL (Seo, Lee, Grover, Shin. NeurIPS 2020, arXiv 2010.13303; Sec. 4 and App. A.2-A.4)
  shared backbone b(s, a) (4 hidden layers, Swish), H = 3 linear heads on [b, z], the same
  context encoder as CaDM, trajectory-wise oracle loss: per segment of M = 10 transitions of one
  task only the head with the smallest segment error is updated (their M transitions are drawn at
  random from one trajectory, which matches our i.i.d. tasks); all heads are trained on all data
  for the first 30% of steps (their first 3 of 10 iterations); at test the head with the smallest
  error on the N = n support transitions is used (their adaptive planning, eq. 3).
  Simplifications: one model instead of an ensemble of 5; fixed-variance heads (MSE); the CaDM
  backward auxiliary loss uses one backward network rather than one per head.

Widths are matched to the reference parameter count like every other baseline.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import BatchedModel, Dims
from .common import MLP, Lin

K_SLOTS = 20          # largest shot count of the protocol (shots 3, 5, 10, 20)
Z_DIM = 10            # both papers: 10-dimensional context vector
BETA = 0.5            # CaDM backward weight
H_HEADS = 3           # T-MCL heads
M_SEG = 10            # T-MCL segment size
WARM = 0.3            # T-MCL: all heads on all data for the first 30% of steps


def _slots(x, u, y, mask, d):
    """Encoder input: K slots of (v, y, u) times mask, plus the mask. [...,K,*] -> [..., K*(2d+m+1)]."""
    s = torch.cat([x[..., -d:], y, u], -1) * mask[..., None]
    return torch.cat([s, mask[..., None]], -1).flatten(-2)


class _ContextModel(BatchedModel):
    family = "adapted"
    descriptor = False
    control_affine = False
    loss = "mse"

    def __init__(self, dims: Dims, seeds, width):
        super().__init__(dims, seeds)
        self.width = width
        d, m = dims.d, dims.m
        self.enc = MLP(self.E, K_SLOTS * (2 * d + m + 1), 2, width, Z_DIM)      # 3 hidden layers
        self.bwd = MLP(self.E, dims.nx - d + m + d + Z_DIM, 3, width, d)       # 4 hidden layers

    def optimizer_spec(self):
        return dict(kind="adam", lr=1e-3, weight_decay=0.0)   # both papers: Adam, lr 1e-3

    def encode(self, cx, cu, cy, mask):
        return self.enc(_slots(cx, cu, cy, mask.to(cx.dtype), self.dims.d))

    def backward_pred(self, x, u, y, z):
        d = self.dims.d
        return self.bwd(torch.cat([x[..., :-d], u, y, z], -1))

    # ------------------------------------------------------------ training batches
    def attach_context(self, b, sampler, t):
        cx, cu, cy, mask = sampler.context(b.idx, b.task, t)
        b.z = self.encode(cx, cu, cy, mask)
        b.y_fwd = b.y


class CaDM(_ContextModel):
    method = "cadm"

    def __init__(self, dims: Dims, seeds, width=200):
        super().__init__(dims, seeds, width)
        self.fwd = MLP(self.E, dims.nx + dims.m + Z_DIM, 3, width, dims.d)     # Vanilla DM: 4 x 200
        self.init_()

    @torch.no_grad()
    def init_(self):
        w = self.width
        self.enc.init_(self.seeds, f"cadm/enc/w{w}")
        self.fwd.init_(self.seeds, f"cadm/fwd/w{w}")
        self.bwd.init_(self.seeds, f"cadm/bwd/w{w}")

    def prepare(self, b, t, sampler):
        self.attach_context(b, sampler, t)
        b.y = torch.cat([b.y_fwd, BETA ** .5 * b.x[..., -self.dims.d:]], -1)

    def forward_train(self, b):
        f = self.fwd(torch.cat([b.x, b.u, b.z], -1))
        bw = self.backward_pred(b.x, b.u, b.y_fwd, b.z)
        return torch.cat([f, BETA ** .5 * bw], -1), torch.zeros(self.E, device=f.device)

    @torch.no_grad()
    def shot(self, pt, n):
        z = self.encode(pt.cx, pt.cu, pt.cy, pt.mask(n))                          # [E,T,Z]
        out = [self.fwd(torch.cat([pt.x, pt.u, z[:, t:t + 1].expand(-1, pt.x.shape[1], -1)], -1))
               for t in range(z.shape[1])]
        return torch.stack(out, 1)


class TMCL(_ContextModel):
    method = "tmcl"

    def __init__(self, dims: Dims, seeds, width=200, steps=None):
        super().__init__(dims, seeds, width)
        self.backbone = MLP(self.E, dims.nx + dims.m, 2, width, width)          # 4 hidden layers incl. output
        self.act = nn.SiLU()
        self.head = Lin(self.E, width + Z_DIM, H_HEADS * dims.d)               # H linear heads, stacked
        self.steps = steps
        self.init_()

    @torch.no_grad()
    def init_(self):
        w = self.width
        self.enc.init_(self.seeds, f"tmcl/enc/w{w}")
        self.backbone.init_(self.seeds, f"tmcl/backbone/w{w}")
        self.head.init_(self.seeds, f"tmcl/head/w{w}")
        self.bwd.init_(self.seeds, f"tmcl/bwd/w{w}")

    def all_heads(self, x, u, z):
        h = torch.cat([self.act(self.backbone(torch.cat([x, u], -1))), z], -1)
        E = h.shape[0]
        out = self.head(h.reshape(E, -1, h.shape[-1]))
        return out.reshape(*h.shape[:-1], H_HEADS, self.dims.d)                 # [...,H,d]

    def prepare(self, b, t, sampler):
        sampler.segments(b, t, M_SEG)                                           # rows grouped by task
        self.attach_context(b, sampler, t)
        b.warm = self.steps is not None and t < WARM * self.steps
        yb = BETA ** .5 * b.x[..., -self.dims.d:]
        if b.warm:
            b.y = torch.cat([b.y_fwd.repeat(1, 1, H_HEADS), yb], -1)
        else:
            b.y = torch.cat([b.y_fwd, yb], -1)

    def forward_train(self, b):
        F_ = self.all_heads(b.x, b.u, b.z)                                      # [E,B,H,d]
        bw = BETA ** .5 * self.backward_pred(b.x, b.u, b.y_fwd, b.z)
        if b.warm:
            f = F_.flatten(-2)
        else:
            E, B = F_.shape[:2]
            S = B // M_SEG
            err = (F_ - b.y_fwd[..., None, :]).square().mean(-1)                # [E,B,H]
            seg = err[:, :S * M_SEG].reshape(E, S, M_SEG, H_HEADS).mean(2)      # [E,S,H]
            h = seg.detach().argmin(-1).repeat_interleave(M_SEG, 1)             # oracle head per segment
            f = torch.gather(F_, 2, h[..., None, None].expand(-1, -1, 1, self.dims.d)).squeeze(2)
        return torch.cat([f, bw], -1), torch.zeros(self.E, device=f.device)

    @torch.no_grad()
    def shot(self, pt, n):
        mask = pt.mask(n)
        z = self.encode(pt.cx, pt.cu, pt.cy, mask)                              # [E,T,Z]
        Fc = self.all_heads(pt.cx, pt.cu, z[:, :, None].expand(-1, -1, pt.cx.shape[2], -1))  # [E,T,K,H,d]
        err = ((Fc - pt.cy[..., None, :]).square().mean(-1) * mask[..., None]).sum(2)     # [E,T,H]
        hstar = err.argmin(-1)                                                  # adaptive head choice
        out = []
        for t in range(z.shape[1]):
            Fq = self.all_heads(pt.x, pt.u, z[:, t:t + 1].expand(-1, pt.x.shape[1], -1))  # [E,Q,H,d]
            out.append(torch.gather(Fq, 2, hstar[:, t, None, None, None].expand(-1, Fq.shape[1], 1,
                                                                                  self.dims.d)).squeeze(2))
        return torch.stack(out, 1)


class ContextSampler:
    """Same-task context rows for every training row; keyed per seed and step (reproducible)."""

    def __init__(self, arrays, seeds):
        self.arrays, self.seeds = arrays, list(seeds)
        task = arrays.task
        self.order = torch.argsort(task, dim=1, stable=True)                     # [E,R]
        T = int(task.max()) + 1
        self.count = torch.stack([torch.bincount(task[e], minlength=T) for e in range(task.shape[0])])
        self.start = torch.cumsum(self.count, 1) - self.count

    def _gen(self, e, t, what):
        from ..rng import torch_generator
        return torch_generator(self.seeds[e], "context", what, t)

    def _same_task(self, task, shape, t, what):
        dev = task.device
        r = torch.stack([torch.rand(*shape[1:], generator=self._gen(e, t, what)) for e in range(len(self.seeds))]).to(dev)
        e = torch.arange(task.shape[0], device=dev).view(-1, *([1] * (len(shape) - 1)))
        tk = task.view(*task.shape, *([1] * (len(shape) - task.dim())))
        j = (r * self.count[e, tk]).long()
        j = torch.minimum(j, self.count[e, tk] - 1)
        return self.order[e, self.start[e, tk] + j]

    def context(self, idx, task, t):
        """[E,B] rows -> cx [E,B,K,nx], cu, cy, mask [E,B,K] (n ~ U{1..K} per row)."""
        E, B = idx.shape
        rows = self._same_task(task, (E, B, K_SLOTS), t, "rows")
        n = torch.stack([torch.randint(1, K_SLOTS + 1, (B,), generator=self._gen(e, t, "n"))
                         for e in range(E)]).to(idx.device)
        mask = (torch.arange(K_SLOTS, device=idx.device) < n[..., None])
        a, ee = self.arrays, torch.arange(E, device=idx.device)[:, None, None]
        return a.x[ee, rows], a.u[ee, rows], a.y[ee, rows], mask

    def segments(self, b, t, M):
        """Regroup a batch into B // M segments of M rows of one task each (in place)."""
        E, B = b.idx.shape
        S = B // M
        anchor_task = b.task[:, :S]
        rows = self._same_task(anchor_task, (E, S, M), t, "segments").reshape(E, S * M)
        nb = self.arrays.batch(rows)
        b.__dict__.update(nb.__dict__)


def build_context_model(method, dims: Dims, seeds, target_params: int, steps: int, width=None):
    from .common import match_width, n_params
    if method == "cadm":
        width = width or match_width(lambda w: n_params(CaDM(dims, (0,), w)), target_params)
        return CaDM(dims, seeds, width)
    if method == "tmcl":
        width = width or match_width(lambda w: n_params(TMCL(dims, (0,), w)), target_params)
        return TMCL(dims, seeds, width, steps=steps)
    raise KeyError(method)
