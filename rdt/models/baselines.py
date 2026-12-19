"""Seed-batched baselines implemented in this repository.

ctx        control-affine descriptor conditioning g0(x,lam) + G(x,lam) u   (main-table ctx)
ctx_spd    f = H(q,lam)^-1 g(x,u,lam), H = L L^T / mean trace + 1e-3 I (local proxy for
           context-conditioned Lagrangian networks; never called DeLaN)
rte_adapt  relational transfer, adapted (BASELINES.md): input [x,u,yhat_a1,yhat_a2,
           lam_t-lam_a1, lam_t-lam_a2], release block1/block2/out layout
camel      CAMEL with multi-output V(x,u) in R^{d x r} and shared task vector w
           (training is the official model's parametrizer math, batched over seeds;
           parity with the official classes is tested in tests/test_baselines.py)

The host class Oracle ("ctx_host"), FE, MAML and Transformer are in rdt/models/host.py.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .. import core
from .base import BatchedModel, Dims
from .common import MLP, SeqMLP, contract_affine


class CtxAffine(BatchedModel):
    method = "ctx"
    family = "local"

    def __init__(self, dims: Dims, seeds, width=256):
        super().__init__(dims, seeds)
        self.width = width
        self.B = MLP(self.E, dims.nx + dims.k, 2, width, dims.d * (1 + dims.m))
        self.init_()

    def init_(self):
        self.B.init_(self.seeds, f"ctx/w{self.width}")

    def apply(self, p, lam):
        x, _, u = p
        return contract_affine(self.B(torch.cat([x, 2 * lam], -1)), u, 1, self.dims.d, self.dims.m)[..., 0, :]


class CtxSpd(BatchedModel):
    method = "ctx_spd"
    family = "local"

    def __init__(self, dims: Dims, seeds, width=256, width_A=64):
        super().__init__(dims, seeds)
        self.width = width
        self.g = MLP(self.E, dims.nx + dims.k, 2, width, dims.d * (1 + dims.m))
        self.H = MLP(self.E, dims.nxq + dims.k, 1, width_A, dims.d * dims.d, scale=0.01)
        self.init_()

    def init_(self):
        self.g.init_(self.seeds, f"ctx_spd/g/w{self.width}")
        self.H.init_(self.seeds, f"ctx_spd/H/w{self.H.net[0].n}")

    def apply(self, p, lam):
        x, xq, u = p
        d = self.dims.d
        h = contract_affine(self.g(torch.cat([x, 2 * lam], -1)), u, 1, d, self.dims.m)[..., 0, :]
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        L = self.H(torch.cat([xq, 2 * lam], -1)).view(*x.shape[:-1], d, d) + eye
        H = L @ L.mT
        H = H / H.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-3 * eye
        return core.solve(H, h.unsqueeze(-1)).squeeze(-1)


class RteAdapted(BatchedModel):
    """RTE (adapted). Anchors are predictions of a frozen single-edit model (``ctx``), or
    true simulator outputs in the privileged variant (separate table)."""
    method = "rte_adapt"
    family = "adapted"
    loss = "mse"
    control_affine = False

    def __init__(self, dims: Dims, seeds, width=64, privileged=False):
        super().__init__(dims, seeds)
        self.privileged = privileged
        if privileged:
            self.method = "rte_privileged"
        d, k, m = dims.d, dims.k, dims.m
        w, hb = width, max(8, width // 4)
        nin = dims.nx + m + 2 * d + 2 * k
        self.width = width
        self.block1 = SeqMLP(self.E, [nin, w, w, hb])
        self.block2 = SeqMLP(self.E, [hb, w, w, hb])
        self.out = SeqMLP(self.E, [hb, 2 * w, d])
        self.init_()

    def init_(self):
        for n in ("block1", "block2", "out"):
            getattr(self, n).init_(self.seeds, f"rte/{n}/w{self.width}")

    def forward_rel(self, x, u, ya1, ya2, d1, d2):
        fin = torch.cat([x, u, ya1, ya2, d1, d2], -1)
        return self.out(self.block2(self.block1(fin)))

    def optimizer_spec(self):
        # release default: Adam lr 1e-3, weight decay 1e-4 (train_mse)
        return dict(kind="adam", lr=1e-3, weight_decay=1e-4)

    def forward_train(self, b):
        z = self.forward_rel(b.x, b.u, b.ya1, b.ya2, b.d1, b.d2)
        return z, torch.zeros(self.E, device=z.device)

    def apply(self, p, lam):
        raise RuntimeError("rte_adapt needs anchors; use rdt.predictors.RtePredictor")


class Camel(BatchedModel):
    """CAMEL: y = V(x,u) w_t + c(x,u), V in R^{d x r}, one task vector per training task."""
    method = "camel"
    family = "official-adapted"
    loss = "mse"
    descriptor = False
    control_affine = False

    def __init__(self, dims: Dims, seeds, n_tasks: int, r: int, width=256):
        super().__init__(dims, seeds)
        self.r, self.n_tasks, self.width = r, n_tasks, width
        nin = dims.nx + dims.m
        self.V = MLP(self.E, nin, 2, width, dims.d * r)
        self.c = MLP(self.E, nin, 2, width, dims.d)
        self.W = nn.Parameter(torch.empty(self.E, n_tasks, r))
        self.init_()
        self.method = f"camel_r{r}"

    @torch.no_grad()
    def init_(self):
        from ..rng import torch_generator
        self.V.init_(self.seeds, f"camel/V/w{self.width}/r{self.r}")
        self.c.init_(self.seeds, f"camel/c/w{self.width}")
        for e, s in enumerate(self.seeds):
            # official: W = abs(randn(T_train, r))
            g = torch_generator(s, "init", "camel/W", self.n_tasks, self.r)
            self.W[e].copy_(torch.randn(self.n_tasks, self.r, generator=g).abs())

    def features(self, x, u):
        return torch.cat([x, u], -1)

    def Vc(self, x, u):
        z = self.features(x, u)
        V = self.V(z).view(*z.shape[:-1], self.dims.d, self.r)
        return V, self.c(z)

    def forward_train(self, b):
        V, c = self.Vc(b.x, b.u)
        w = torch.gather(self.W, 1, b.task.unsqueeze(-1).expand(-1, -1, self.r))  # [E,B,r]
        return (V @ w.unsqueeze(-1)).squeeze(-1) + c, torch.zeros(self.E, device=b.x.device)

    def optimizer_spec(self):
        return dict(kind="adam", lr=5e-3, weight_decay=0.0)  # official example: Adam lr 0.005

    # -------- known descriptor: official calibrate() with W_star = [1, lam]
    def calibrate(self, train_lams: np.ndarray):
        """Returns transform [E, k+1, r] such that w(lam) = transform^T [1, lam]."""
        from .camel_official import calibrate_transform
        Ws = np.concatenate([np.ones((len(train_lams), 1)), train_lams], 1)
        return torch.stack([torch.as_tensor(calibrate_transform(self.W[e].detach().cpu(), Ws), dtype=torch.float32)
                            for e in range(self.E)]).to(self.W.device)

    def predict_known(self, x, u, lam, transform):
        V, c = self.Vc(x, u)
        Ws = torch.cat([torch.ones_like(lam[..., :1]), lam], -1)            # [E,N,k+1]
        w = torch.einsum("esr,ens->enr", transform, Ws)
        return (V @ w.unsqueeze(-1)).squeeze(-1) + c

    # -------- unknown descriptor: shared w over all n*d residuals with the release ridge
    def adapt(self, cx, cu, cy, mask):
        """cx [E,J,n,nx] cu [E,J,n,m] cy [E,J,n,d] mask [E,J,n] -> w [E,J,r]."""
        V, c = self.Vc(cx, cu)
        M = mask.to(V.dtype)[..., None, None]
        X = (V * M).flatten(-3, -2).double()                     # [E,J,n*d,r]
        Y = ((cy - c) * mask.to(V.dtype)[..., None]).flatten(-2).double()
        ridge = 1e-7 * 2  # release: lambd * len(data) with data = (points, targets)
        G = X.mT @ X + ridge * torch.eye(self.r, dtype=X.dtype, device=X.device)
        return torch.linalg.solve(G, (X.mT @ Y.unsqueeze(-1))).squeeze(-1).float()

    def predict_w(self, x, u, w):
        V, c = self.Vc(x, u)
        return (V @ w.unsqueeze(-1)).squeeze(-1) + c
