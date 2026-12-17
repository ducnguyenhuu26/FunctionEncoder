"""Our operator heads and the additive ablations, as standalone modules with explicit parts.

| ID         | metric / operator                                   | penalty                        |
|------------|-----------------------------------------------------|--------------------------------|
| psd_v2     | partition(): common trace scale, relative floor     | mean sq. entry of D_j, j>0     |
| psd_v1     | unnormalized L L^T, absolute 1e-3 I in block 0      | same formula on raw blocks     |
| lft        | free A_j(q), P = I + sum lam_j A_j                  | mean sq. entry of A_j          |
| lftx       | free A_j(q, v) (velocity-dependent, optional)       | mean sq. entry of A_j          |
| add_linear | A_j = 0, f0 + sum lam_j b_j                         | none                           |
| add_quad   | f0 + sum lam_j b_j + lam_j^2 c_j                    | none                           |

No head creates an unused module. The numerator component name and shape are identical
for psd_v2, psd_v1, lft, lftx and add_linear, so they share initialization per seed.
"""
from __future__ import annotations

import torch

from .. import core
from .base import BatchedModel, Dims
from .common import MLP, contract_affine


class _Numerator(BatchedModel):
    """(q,v) features -> (nb) x d x (1+m) coefficients, contracted with [1,u]."""

    def __init__(self, dims: Dims, seeds, width: int, nb: int):
        super().__init__(dims, seeds)
        self.nb, self.width = nb, width
        self.B = MLP(self.E, dims.nx, 2, width, nb * dims.d * (1 + dims.m), scale=0.1)

    def numerator(self, x, u):
        return contract_affine(self.B(x), u, self.nb, self.dims.d, self.dims.m)

    def init_numerator(self):
        self.B.init_(self.seeds, f"numerator/w{self.width}/nb{self.nb}")


class PsdHead(_Numerator):
    family = "ours"
    operator = True

    def __init__(self, dims: Dims, seeds, width=256, width_A=64, variant="v2", floor=1e-3):
        super().__init__(dims, seeds, width, dims.k + 1)
        if variant not in ("v1", "v2"):
            raise ValueError(variant)
        self.variant, self.floor = variant, floor
        self.method = "psd_v2" if variant == "v2" else "psd_v1"
        d, k = dims.d, dims.k
        self.A = MLP(self.E, dims.nxq, 1, width_A, (k + 1) * d * d, scale=0.01)
        self.init_()

    def init_(self):
        self.init_numerator()
        self.A.init_(self.seeds, f"metric/psd/w{self.A.net[0].n}")

    def blocks(self, xq):
        d, k = self.dims.d, self.dims.k
        raw = self.A(xq).view(*xq.shape[:-1], k + 1, d, d)
        core.fp_guard(raw)
        return core.partition(raw, self.floor) if self.variant == "v2" else core.partition_v1(raw, 1e-3)

    def parts(self, x, xq, u):
        return self.numerator(x, u), self.blocks(xq)

    def apply(self, p, lam):
        h, blocks = p
        return core.predict(h, blocks, lam)

    def jac(self, p, lam):
        h, blocks = p
        return core.predict(h, blocks, lam, jacobian=True)

    def reg(self, p):
        # mean over samples, edited blocks and both matrix indices; D_0 excluded
        return core.penalty(p[1]).flatten(1).mean(1)

    # composition rules on the same checkpoint
    def singles(self, p, lam):
        """f at lam_j e_j for every j: [...,k,d]."""
        k = lam.shape[-1]
        eye = torch.eye(k, device=lam.device, dtype=lam.dtype)
        L = lam.unsqueeze(-2) * eye
        h, blocks = p
        return core.predict(h.unsqueeze(-3), blocks.unsqueeze(-4), L)

    def nominal(self, p):
        return p[0][..., 0, :]

    def compose(self, f0, effects, p, lam):
        return core.compose(f0, effects, p[1], lam)

    def chain(self, p, lam, order):
        return core.chain(p[0], p[1], lam, order)

    def operators(self, p):
        return core.psd_operators(p[1])

    def diagnostics(self, p, lam):
        """Condition numbers of D and M, min singular value of P = D^-1 M."""
        D, M = core.pencil(p[1], lam)
        P = torch.linalg.solve(D, M)
        return dict(cond_D=torch.linalg.cond(D), cond_M=torch.linalg.cond(M),
                    min_sv_P=torch.linalg.svdvals(P)[..., -1])


class LftHead(_Numerator):
    family = "ours"
    operator = True

    def __init__(self, dims: Dims, seeds, width=256, width_A=64, velocity=False):
        super().__init__(dims, seeds, width, dims.k + 1)
        self.velocity = velocity
        self.method = "lftx" if velocity else "lft"
        d, k = dims.d, dims.k
        self.A = MLP(self.E, dims.nx if velocity else dims.nxq, 1, width_A, k * d * d, scale=0.01)
        self.init_()

    def init_(self):
        self.init_numerator()
        self.A.init_(self.seeds, f"metric/lft{'x' if self.velocity else ''}/w{self.A.net[0].n}")

    def ops_A(self, x, xq):
        d, k = self.dims.d, self.dims.k
        inp = x if self.velocity else xq
        return self.A(inp).view(*inp.shape[:-1], k, d, d)

    def parts(self, x, xq, u):
        return self.numerator(x, u), self.ops_A(x, xq)

    def apply(self, p, lam):
        return core.lft_predict(p[0], p[1], lam)

    def jac(self, p, lam):
        return core.lft_predict(p[0], p[1], lam, jacobian=True)

    def reg(self, p):
        return p[1].square().flatten(1).mean(1)

    def singles(self, p, lam):
        k = lam.shape[-1]
        eye = torch.eye(k, device=lam.device, dtype=lam.dtype)
        return core.lft_predict(p[0].unsqueeze(-3), p[1].unsqueeze(-4), lam.unsqueeze(-2) * eye)

    def nominal(self, p):
        return p[0][..., 0, :]

    def compose(self, f0, effects, p, lam):
        return core.lft_compose(f0, effects, p[1], lam)

    def chain(self, p, lam, order):
        return core.lft_chain(p[0], p[1], lam, order)

    def operators(self, p):
        return p[1]

    def diagnostics(self, p, lam):
        d = p[1].shape[-1]
        eye = torch.eye(d, device=lam.device, dtype=lam.dtype)
        P = eye + (lam[..., :, None, None] * p[1]).sum(-3)
        return dict(cond_P=torch.linalg.cond(P), min_sv_P=torch.linalg.svdvals(P)[..., -1])


class AddHead(_Numerator):
    """add_linear: f0 + sum lam_j b_j.  add_quad: + sum lam_j^2 c_j (legacy additive regressor)."""
    family = "local"

    def __init__(self, dims: Dims, seeds, width=256, quadratic=True):
        super().__init__(dims, seeds, width, 1 + (2 if quadratic else 1) * dims.k)
        self.quadratic = quadratic
        self.method = "add_quad" if quadratic else "add_linear"
        self.init_()

    def init_(self):
        self.init_numerator()

    def parts(self, x, xq, u):
        return self.numerator(x, u)

    def apply(self, h, lam):
        coef = torch.cat([lam, lam.square()], -1) if self.quadratic else lam
        return h[..., 0, :] + torch.einsum("...j,...jd->...d", coef, h[..., 1:, :])

    def contrasts(self, h):
        """Learned contrast functions [..., n_contrasts, d] (for the span proxy)."""
        return h[..., 1:, :]


class PairRepairHead(PsdHead):
    """E5 repair: psd_v2 numerator plus one product term lam_a lam_b b_ab(x,u)."""

    def __init__(self, dims: Dims, seeds, pair_idx, width=256, width_A=64, floor=1e-3):
        self.pair_idx = tuple(int(i) for i in pair_idx)
        BatchedModel.__init__(self, dims, seeds)
        self.nb, self.width = dims.k + 2, width
        self.B = MLP(self.E, dims.nx, 2, width, self.nb * dims.d * (1 + dims.m), scale=0.1)
        self.variant, self.floor = "v2", floor
        self.method = "psd_v2_pair"
        d, k = dims.d, dims.k
        self.A = MLP(self.E, dims.nxq, 1, width_A, (k + 1) * d * d, scale=0.01)
        self.init_()

    def parts(self, x, xq, u):
        return self.numerator(x, u), self.blocks(xq)

    def apply(self, p, lam):
        h, blocks = p
        a, b = self.pair_idx
        base = core.predict(h[..., :-1, :], blocks, lam)
        D, M = core.pencil(blocks, lam)
        extra = (lam[..., a] * lam[..., b])[..., None] * h[..., -1, :]
        return base + torch.linalg.solve(M, (D @ extra.unsqueeze(-1))).squeeze(-1)

    def jac(self, p, lam):
        return BatchedModel.jac(self, p, lam)

    def singles(self, p, lam):
        h, blocks = p
        return PsdHead.singles(self, (h[..., :-1, :], blocks), lam)

    def chain(self, p, lam, order):
        raise NotImplementedError("chain is defined for single-edit transforms only")
