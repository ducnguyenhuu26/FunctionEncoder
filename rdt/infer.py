"""Descriptor inference from a context (METHOD.md, unknown descriptor).

``gauss_newton`` is the reference algorithm of rdt_spec/starter/gn.py (identical updates,
tested for equality) that additionally reports rejected steps per problem. The callback
gets lam [...,k] and returns (prediction [...,n,d], Jacobian [...,n,d,k]).
"""
from __future__ import annotations

import torch

from .core import solve

BOX = (-0.85, 1.5)


@torch.no_grad()
def gauss_newton(callback, y, mask, k, steps=12, sigma=.05, threshold=3., inits=(0., -.15)):
    if y.dtype not in (torch.float32, torch.float64) or mask.shape != y.shape[:-1]:
        raise ValueError("check dtype or mask")
    if not mask.bool().any(-1).all() or not torch.isfinite(y).all():
        raise ValueError("require at least one observation, finite zero padding")
    valid = mask.bool().unsqueeze(-1)
    var = sigma ** 2 + .02 ** 2
    prior = 4.
    eye = torch.eye(k, dtype=y.dtype, device=y.device)

    def evaluate(l):
        z, J = callback(l)
        r = torch.where(valid, y - z, 0.)
        a = r.abs()
        rho = torch.where(a <= threshold, .5 * r.square(), threshold * (a - .5 * threshold))
        loss = rho.sum((-1, -2)) / var + .5 * prior * l.square().sum(-1)
        return loss, r, J

    def run(init):
        l = y.new_full((*y.shape[:-2], k), init)
        damping = torch.full_like(l[..., 0], .01)
        rejected = torch.zeros_like(l[..., 0], dtype=torch.long)
        loss, r, J = evaluate(l)
        for _ in range(steps):
            w = valid.to(y.dtype) * (threshold / r.abs().clamp_min(threshold))
            B = J.flatten(-3, -2)
            WT = B.mT * w.flatten(-2).unsqueeze(-2)
            H = WT @ B / var + prior * eye
            g = (WT @ r.flatten(-2).unsqueeze(-1)).squeeze(-1) / var - prior * l
            system = H + damping[..., None, None] * torch.diag_embed(H.diagonal(dim1=-2, dim2=-1))
            delta = solve(system, g.unsqueeze(-1)).squeeze(-1)
            cand = (l + delta).clamp(*BOX)
            new, nr, nJ = evaluate(cand)
            ok = new < loss
            rejected += (~ok).long()
            l = torch.where(ok[..., None], cand, l)
            r = torch.where(ok[..., None, None], nr, r)
            J = torch.where(ok[..., None, None, None], nJ, J)
            loss = torch.where(ok, new, loss)
            damping = torch.where(ok, damping / 3, damping * 10).clamp(1e-6, 1e8)
        return l, loss, rejected

    a, ca, ra = run(inits[0])
    b, cb, rb = run(inits[1])
    pick_a = ca <= cb
    l = torch.where(pick_a[..., None], a, b)
    best = torch.minimum(ca, cb)
    if not torch.isfinite(l).all() or not torch.isfinite(best).all():
        raise ArithmeticError("nonfinite estimate")
    return l, best, dict(rejected=torch.where(pick_a, ra, rb), rejected_total=ra + rb)


def infer_descriptor(model, parts_ctx, cy, mask, k, steps=12, sigma=.05):
    """parts_ctx: model parts for contexts flattened as [E, T*n]. cy [E,T,n,d], mask [E,T,n].
    Returns lam_hat [E,T,k], objective, stats."""
    E, T, n, d = cy.shape

    def callback(l):
        L = l.unsqueeze(-2).expand(E, T, n, k).reshape(E, T * n, k)
        f, J = model.jac(parts_ctx, L)
        return f.reshape(E, T, n, d), J.reshape(E, T, n, d, k)

    return gauss_newton(callback, cy, mask, k, steps=steps, sigma=sigma)
