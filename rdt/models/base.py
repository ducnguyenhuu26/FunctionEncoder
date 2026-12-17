"""Interface shared by every seed-batched model.

A descriptor-conditioned model splits prediction into ``parts(x, xq, u)`` (everything
that does not depend on the descriptor, computed once per input) and ``apply(parts, lam)``.
Shapes: x [E,N,nx], xq [E,N,nxq], u [E,N,m], lam [E,N,k] -> [E,N,d].
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class Dims:
    nx: int
    nxq: int
    m: int
    d: int
    k: int


class Batch:
    """Minibatch of one training step, all tensors [E,B,...]."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class BatchedModel(nn.Module):
    method = "base"
    family = "local"          # 'ours', 'local' (our implementation of a baseline), 'adapted', 'official'
    descriptor = True         # conditioned on a known descriptor
    operator = False          # exposes (h, blocks/A) for composition rules
    control_affine = True     # prediction affine in u (usable by the shared controller)
    loss = "huber"            # 'huber' (2*Huber(3), ours) or 'mse' (upstream baselines)

    def __init__(self, dims: Dims, seeds):
        super().__init__()
        self.dims = dims
        self.seeds = tuple(int(s) for s in seeds)
        self.E = len(self.seeds)

    # --------------------------------------------------------------- prediction
    def parts(self, x, xq, u):
        return (x, xq, u)

    def apply(self, p, lam):
        raise NotImplementedError

    def reg(self, p):
        return torch.zeros(self.E, device=self.device)

    def predict(self, x, xq, u, lam):
        return self.apply(self.parts(x, xq, u), lam)

    def jac(self, p, lam):
        """Prediction and descriptor Jacobian [...,d,k] by forward-mode autodiff."""
        k = lam.shape[-1]
        f = self.apply(p, lam)
        cols = []
        for j in range(k):
            t = torch.zeros_like(lam)
            t[..., j] = 1
            _, dj = torch.func.jvp(lambda l: self.apply(p, l), (lam,), (t,))
            cols.append(dj)
        return f, torch.stack(cols, -1)

    def forward_train(self, b: Batch):
        p = self.parts(b.x, b.xq, b.u)
        return self.apply(p, b.lam), self.reg(p)

    # --------------------------------------------------------------- bookkeeping
    @property
    def device(self):
        return next(self.parameters()).device

    def init_(self):
        """Keyed initialisation; subclasses call MLP.init_ for each component."""
        raise NotImplementedError

    def optimizer_spec(self) -> dict:
        """Ours and local proxies: AdamW + OneCycle (legacy run). Upstream baselines override."""
        return dict(kind="adamw_onecycle", lr=2e-3, weight_decay=1e-5, pct_start=0.05)

    def describe(self) -> dict:
        from .common import n_params
        return dict(method=self.method, family=self.family, params_per_seed=n_params(self),
                    loss=self.loss, optimizer=self.optimizer_spec())
