"""Operator heads as pure tensor functions. Prefix axes are arbitrary (seed, sample, ...).

* PSD (psd_v2, psd_v1): blocks D_i, M = D_0 + sum_j (1+lam_j) D_j, f = M^-1 D (f_0 + sum lam_j b_j).
* Free A (lft): P = I + sum_j lam_j A_j, f = P^-1 (f_0 + sum lam_j b_j).

``partition``, ``penalty``, ``pencil`` and ``witness`` are the reference definitions from
rdt_spec/starter/rdt_core.py, re-exported unchanged. ``predict``, ``compose`` and
``chain`` are the reference formulas with ``torch.linalg.solve`` replaced by ``solve``:
the same LU routine (``solve_ex``) without the per-call host synchronisation of the error
check. Solve status is accumulated on the device and read by the trainer at log points
(METHOD.md: check solve status; an optimized batched solve must match the reference,
gradients included - asserted bitwise in tests/rdt/test_core.py). Everything here must
run outside autocast in FP32 or FP64.
"""
from __future__ import annotations

import torch

from . import _starter_core as ref
from ._starter_core import RIDGE, partition, pencil, penalty, witness  # noqa: F401

__all__ = ["RIDGE", "partition", "partition_v1", "penalty", "pencil", "predict", "compose", "witness",
           "chain", "lft_predict", "lft_compose", "lft_chain", "lft_operators", "psd_operators",
           "check_finite", "fp_guard", "solve", "solve_failed", "ref"]

_STATUS: dict = {}


def solve(A, B):
    """torch.linalg.solve without the synchronising error check; failures are recorded."""
    X, info = torch.linalg.solve_ex(A, B, check_errors=False)
    bad = (info != 0).any()
    prev = _STATUS.get(info.device)
    _STATUS[info.device] = bad if prev is None else (prev | bad)
    return X


def solve_failed(reset=True) -> bool:
    """True if any solve since the last call reported a singular factor (syncs once)."""
    out = any(bool(v) for v in _STATUS.values())
    if reset:
        _STATUS.clear()
    return out


def predict(h, blocks, lam, jacobian=False):
    D, M = pencil(blocks, lam)
    b = h[..., 1:, :].mT
    rhs = h[..., 0, :, None] + b @ lam.unsqueeze(-1)
    f = solve(M, D @ rhs)
    if not jacobian:
        return f.squeeze(-1)
    acts = (blocks[..., 1:, :, :] @ f.unsqueeze(-3)).squeeze(-1).mT
    return f.squeeze(-1), solve(M, D @ b - acts)


def compose(f0, effects, blocks, lam):
    _, M = pencil(blocks, lam)
    total = effects.sum(-2)
    other = total.unsqueeze(-2) - effects
    rhs = (lam[..., :, None, None] * (blocks[..., 1:, :, :] @ other.unsqueeze(-1))).sum(-3)
    return f0 + total - solve(M, rhs).squeeze(-1)


def chain(h, blocks, lam, order):
    D = blocks.sum(-3)
    f = h[..., 0, :]
    for j in order:
        rhs = (f + lam[..., j, None] * h[..., j + 1, :]).unsqueeze(-1)
        f = solve(D + lam[..., j, None, None] * blocks[..., j + 1, :, :], D @ rhs).squeeze(-1)
    return f


def fp_guard(*tensors):
    for t in tensors:
        if t.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"operator heads require FP32 or FP64, got {t.dtype}")
    if torch.is_autocast_enabled():
        raise RuntimeError("operator heads must run outside autocast")


def check_finite(name, *tensors):
    for t in tensors:
        if not torch.isfinite(t).all():
            raise FloatingPointError(f"nonfinite values in {name}")


def partition_v1(raw, ridge=1e-3):
    """psd_v1: original unnormalized blocks G_i = L_i L_i^T, absolute ridge in block 0.
    raw [...,k+1,d,d] raw metric outputs. Zero raw reproduces the historical init."""
    if raw.dtype not in (torch.float32, torch.float64):
        raise ValueError("use FP32 or FP64")
    d = raw.shape[-1]
    eye = torch.eye(d, device=raw.device, dtype=raw.dtype)
    L = torch.cat((raw[..., :1, :, :] + eye, raw[..., 1:, :, :] + 0.3 * eye), dim=-3)
    G = L @ L.mT
    return torch.cat((G[..., :1, :, :] + ridge * eye, G[..., 1:, :, :]), dim=-3)


def psd_operators(blocks):
    """A_j = D^-1 D_j for diagnostics, [...,k,d,d]."""
    D = blocks.sum(-3)
    return solve(D.unsqueeze(-3), blocks[..., 1:, :, :])


# ----------------------------------------------------------------- free A (lft)

def _lft_P(A, lam):
    d = A.shape[-1]
    eye = torch.eye(d, device=A.device, dtype=A.dtype)
    return eye + (lam[..., :, None, None] * A).sum(-3)


def lft_predict(h, A, lam, jacobian=False):
    """h [...,k+1,d], A [...,k,d,d], lam [...,k]. Same API as ``predict`` with
    M, D, D_j replaced by P, I, A_j (METHOD.md, unknown descriptor)."""
    P = _lft_P(A, lam)
    b = h[..., 1:, :].mT
    rhs = h[..., 0, :, None] + b @ lam.unsqueeze(-1)
    f = solve(P, rhs)
    if not jacobian:
        return f.squeeze(-1)
    acts = (A @ f.unsqueeze(-3)).squeeze(-1).mT
    return f.squeeze(-1), solve(P, b - acts)


def lft_compose(f0, effects, A, lam):
    """Exact identity for free A: f = a - P^-1 sum_j lam_j A_j sum_{i!=j} d_i."""
    P = _lft_P(A, lam)
    total = effects.sum(-2)
    other = total.unsqueeze(-2) - effects
    rhs = (lam[..., :, None, None] * (A @ other.unsqueeze(-1))).sum(-3)
    return f0 + total - solve(P, rhs).squeeze(-1)


def lft_chain(h, A, lam, order):
    d = A.shape[-1]
    eye = torch.eye(d, device=A.device, dtype=A.dtype)
    f = h[..., 0, :]
    for j in order:
        rhs = (f + lam[..., j, None] * h[..., j + 1, :]).unsqueeze(-1)
        f = solve(eye + lam[..., j, None, None] * A[..., j, :, :], rhs).squeeze(-1)
    return f


def lft_operators(A):
    return A
