"""Uniform prediction interface over every method, on stacked panels.

PanelTensors stacks one panel per seed (normalized with that seed's training scales).
Predictors expose
    zero(pt, lam)  -> [E,T,Q,d]                 known descriptor (lam [E,T,k])
    shot(pt, n)    -> ([E,T,Q,d], lam_hat|None, stats)   n context transitions
Primary evaluation never touches the simulator: PanelTensors is built from cached arrays.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from .data import CONTEXT_SIZE, Panel, Scales
from .infer import infer_descriptor
from .models.base import BatchedModel


class PanelTensors:
    def __init__(self, panels: list[Panel], scales: list[Scales], env, device, host_inputs=False):
        T = lambda a: torch.as_tensor(np.stack(a), dtype=torch.float32, device=device)
        self.E, self.Tn = len(panels), len(panels[0].tasks)
        self.panels, self.env = panels, env
        self.x = T([sc.x(env, p.q, p.v) for p, sc in zip(panels, scales)])
        self.xq = T([sc.xq(env, p.q) for p, sc in zip(panels, scales)])
        self.u = T([p.u for p in panels])
        self.y = T([sc.y(p.y_raw) for p, sc in zip(panels, scales)])                 # [E,T,Q,d]
        self.f0 = T([sc.y(p.f0_raw) for p, sc in zip(panels, scales)])               # privileged
        self.singles = T([sc.y(p.singles_raw) for p, sc in zip(panels, scales)])     # privileged [E,T,k,Q,d]
        self.lam = T([p.lams for p in panels])                                        # [E,T,k]
        n = CONTEXT_SIZE
        self.cx = T([sc.x(env, p.cq.reshape(-1, p.cq.shape[-1]), p.cv.reshape(-1, p.cv.shape[-1])).reshape(self.Tn, n, -1)
                     for p, sc in zip(panels, scales)])
        self.cxq = T([sc.xq(env, p.cq.reshape(-1, p.cq.shape[-1])).reshape(self.Tn, n, -1) for p, sc in zip(panels, scales)])
        self.cu = T([p.cu for p in panels])
        self.cy = T([sc.y(p.cy_raw) + 0.05 * p.cz for p, sc in zip(panels, scales)])  # noisy context labels
        self.valid = torch.as_tensor(np.stack([p.valid for p in panels]), device=device)
        self.hash = [p.hash() for p in panels]
        self.Q = self.x.shape[1]
        self.device = device

    def mask(self, n):
        m = torch.zeros(self.E, self.Tn, CONTEXT_SIZE, dtype=torch.bool, device=self.device)
        m[..., :n] = True
        return m

    def ctx_flat(self):
        E, T, n = self.E, self.Tn, CONTEXT_SIZE
        return (self.cx.reshape(E, T * n, -1), self.cxq.reshape(E, T * n, -1), self.cu.reshape(E, T * n, -1))


def _expand(lam, Q):
    """lam [E,T,k] -> [E,T*Q,k] aligned with inputs repeated per task."""
    E, T, k = lam.shape
    return lam[:, :, None].expand(E, T, Q, k).reshape(E, T * Q, k)


class DescriptorPredictor:
    """Any BatchedModel with parts/apply (ours, lft, add_*, ctx, ctx_spd)."""
    track = "primary"

    def __init__(self, model: BatchedModel, chunk_tasks=16):
        self.model, self.method, self.chunk = model, model.method, chunk_tasks

    @torch.no_grad()
    def zero(self, pt: PanelTensors, lam=None):
        lam = pt.lam if lam is None else lam
        p = self.model.parts(pt.x, pt.xq, pt.u)
        out = []
        for t in range(lam.shape[1]):
            L = lam[:, t:t + 1].expand(-1, pt.Q, -1)
            out.append(self.model.apply(p, L))
        return torch.stack(out, 1)

    @torch.no_grad()
    def shot(self, pt: PanelTensors, n: int):
        cp = self.model.parts(*pt.ctx_flat())
        lam_hat, obj, st = infer_descriptor(self.model, cp, pt.cy, pt.mask(n), pt.lam.shape[-1])
        return self.zero(pt, lam_hat), lam_hat, dict(gn_objective=obj, gn_rejected=st["rejected"].float())


class RtePredictor:
    """RTE (adapted): a1 = nominal, a2 = training single edit nearest to lam_t (ties: factor
    order, then level order). Anchors predicted by the frozen ctx; privileged variant uses
    true simulator outputs supplied by the caller."""

    def __init__(self, rte, anchor_model, train_lams: np.ndarray, privileged_anchor=None):
        self.model, self.anchor, self.method = rte, anchor_model, rte.method
        self.train_lams = torch.as_tensor(train_lams, dtype=torch.float32)
        self.privileged_anchor = privileged_anchor
        self.track = "privileged" if privileged_anchor is not None else "primary"

    def nearest_single(self, lam):
        L = self.train_lams.to(lam.device)
        singles = L[1:]                                    # factor-major, level order
        dist = (lam[..., None, :] - singles).square().sum(-1)
        return dist.argmin(-1) + 1                         # argmin returns the first index: factor order

    @torch.no_grad()
    def zero(self, pt: PanelTensors, lam=None):
        lam = pt.lam if lam is None else lam
        L = self.train_lams.to(lam.device)
        a2 = self.nearest_single(lam)                      # [E,T]
        out = []
        for t in range(lam.shape[1]):
            lt = lam[:, t:t + 1].expand(-1, pt.Q, -1)
            la1 = torch.zeros_like(lt)
            la2 = L[a2[:, t]][:, None].expand(-1, pt.Q, -1)
            if self.privileged_anchor is None:
                p = self.anchor.parts(pt.x, pt.xq, pt.u)
                ya1, ya2 = self.anchor.apply(p, la1), self.anchor.apply(p, la2)
            else:
                ya1, ya2 = self.privileged_anchor(pt, a2[:, t])
            out.append(self.model.forward_rel(pt.x, pt.u, ya1, ya2, lt - la1, lt - la2))
        return torch.stack(out, 1)


class CamelPhiPredictor:
    """Official CAMEL calibrate() with W_star = [1, lam] over the training tasks."""
    track = "primary"

    def __init__(self, camel, train_lams):
        self.model, self.method = camel, "camel_phi" + camel.method[len("camel"):]
        self.transform = camel.calibrate(np.asarray(train_lams))

    @torch.no_grad()
    def zero(self, pt, lam=None):
        lam = pt.lam if lam is None else lam
        out = [self.model.predict_known(pt.x, pt.u, lam[:, t:t + 1].expand(-1, pt.Q, -1), self.transform)
               for t in range(lam.shape[1])]
        return torch.stack(out, 1)


class CamelShotPredictor:
    track = "primary"

    def __init__(self, camel):
        self.model, self.method = camel, camel.method

    @torch.no_grad()
    def shot(self, pt, n):
        w = self.model.adapt(pt.cx, pt.cu, pt.cy, pt.mask(n))                      # [E,T,r]
        out = [self.model.predict_w(pt.x, pt.u, w[:, t:t + 1].expand(-1, pt.Q, -1)) for t in range(pt.Tn)]
        return torch.stack(out, 1), None, {}


class HostPredictor:
    """FEtransfer models, one per seed. Inputs [features, u]."""
    track = "primary"

    def __init__(self, method, models):
        self.method, self.models = method, models

    def _inputs(self, pt):
        xs = torch.cat([pt.x, pt.u], -1)                       # [E,Q,nin]
        cx = torch.cat([pt.cx, pt.cu], -1)                     # [E,T,20,nin]
        return xs, cx

    def zero(self, pt, lam=None):
        from .models.host import host_predict
        lam = pt.lam if lam is None else lam
        xs, cx = self._inputs(pt)
        out = []
        for e, m in enumerate(self.models):
            X = xs[e][None].expand(pt.Tn, -1, -1)
            out.append(host_predict(self.method, m, cx[e][:, :1], pt.cy[e][:, :1], X, lam=lam[e]))
        return torch.stack(out)

    def shot(self, pt, n):
        from .models.host import host_predict
        xs, cx = self._inputs(pt)
        out = []
        for e, m in enumerate(self.models):
            X = xs[e][None].expand(pt.Tn, -1, -1).contiguous()
            out.append(host_predict(self.method, m, cx[e][:, :n].contiguous(), pt.cy[e][:, :n].contiguous(), X))
        return torch.stack(out), None, {}


class SplitSearchPredictor:
    """Splitting search (adapted from Serrano et al., no released code). Dictionary = our
    frozen single-edit residuals f_{t e_j} - f_0 at the training levels. Beam search (width
    8, at most 5 terms, stop when the best score improves by < 5%) over sums of residuals,
    one term per factor at most, scored by SSE on the n context transitions."""
    track = "primary"
    method = "split_search"

    def __init__(self, head, train_levels, width=8, max_len=5, tol=0.05):
        self.head, self.levels = head, torch.as_tensor(train_levels, dtype=torch.float32)
        self.width, self.max_len, self.tol = width, max_len, tol

    def _atoms(self, x, xq, u, k):
        p = self.head.parts(x, xq, u)
        f0 = self.head.apply(p, torch.zeros(*x.shape[:-1], k, device=x.device))
        atoms, ids = [], []
        for j in range(k):
            for t in self.levels.tolist():
                lam = torch.zeros(*x.shape[:-1], k, device=x.device)
                lam[..., j] = t
                atoms.append(self.head.apply(p, lam) - f0)
                ids.append((j, t))
        return f0, torch.stack(atoms, -2), ids                  # [..,d], [..,A,d]

    @torch.no_grad()
    def shot(self, pt, n):
        """Batched beam search over all (seed, task) problems at once. Beam states are
        bitmasks over dictionary atoms; duplicates are removed before selection."""
        E, T, C = pt.E, pt.Tn, CONTEXT_SIZE
        k = pt.lam.shape[-1]
        cx, cxq, cu = pt.ctx_flat()
        f0c, Ac, ids = self._atoms(cx, cxq, cu, k)
        A = len(ids)
        d = pt.y.shape[-1]
        P = E * T
        dev = pt.device
        msk = pt.mask(n).reshape(P, C, 1).to(f0c.dtype)
        resid0 = ((pt.cy - f0c.view(E, T, C, d)).reshape(P, C, d) * msk).reshape(P, C * d)
        atoms = (Ac.view(E, T, C, A, d).reshape(P, C, A, d) * msk[:, :, None]).permute(0, 2, 1, 3).reshape(P, A, C * d)
        bit = (1 << torch.arange(A, device=dev)).long()
        fac = torch.as_tensor([j for j, _ in ids], device=dev)
        fac_bits = torch.stack([bit[fac == j].sum() for j in range(k)])              # [k] codes of each factor (no integer matmul: CUDA lacks it)

        def score(codes):                                     # codes [P,M] -> SSE [P,M]
            mh = ((codes[..., None] & bit) != 0).to(atoms.dtype)                   # [P,M,A]
            r = resid0[:, None] - mh @ atoms
            return r.square().sum(-1)

        codes = torch.zeros(P, 1, dtype=torch.long, device=dev)
        sc = score(codes)
        best_code, best = codes[:, 0].clone(), sc[:, 0].clone()
        active = torch.ones(P, dtype=torch.bool, device=dev)
        for _ in range(self.max_len):
            W = codes.shape[1]
            cand = codes[:, :, None] | bit                                          # [P,W,A]
            used = torch.zeros_like(cand, dtype=torch.bool)
            for j in range(k):
                has = (codes & fac_bits[j]) != 0                                   # [P,W]
                used |= has[:, :, None] & (fac == j)
            bad = used | ~torch.isfinite(sc)[:, :, None]
            cand = cand.reshape(P, W * A)
            cs = score(cand)
            cs = torch.where(bad.reshape(P, W * A), torch.inf, cs)
            order = cand.argsort(1)                                                 # dedup equal codes
            sc_sorted, cd_sorted = cs.gather(1, order), cand.gather(1, order)
            dup = torch.zeros_like(cd_sorted, dtype=torch.bool)
            dup[:, 1:] = cd_sorted[:, 1:] == cd_sorted[:, :-1]
            sc_sorted = torch.where(dup, torch.inf, sc_sorted)
            top = sc_sorted.topk(min(self.width, sc_sorted.shape[1]), largest=False)
            codes, sc = cd_sorted.gather(1, top.indices), top.values
            improve = active & torch.isfinite(sc[:, 0]) & (sc[:, 0] <= best * (1 - self.tol))
            best_code = torch.where(improve, codes[:, 0], best_code)
            best = torch.where(improve, sc[:, 0], best)
            active &= improve
            if not active.any():
                break
        mh = ((best_code[:, None] & bit) != 0).float().view(E, T, A)
        f0q, Aq, _ = self._atoms(pt.x, pt.xq, pt.u, k)
        preds = f0q[:, None] + torch.einsum("eta,eqad->etqd", mh, Aq)
        lev = torch.as_tensor([t for _, t in ids], device=dev)
        lam_hat = torch.einsum("eta,aj->etj", mh * lev, torch.nn.functional.one_hot(fac, k).float())
        return preds, lam_hat, dict(n_terms=mh.sum(-1))


class SpanPredictor:
    """Local ridge proxy (never called Function Encoder): free ridge weights on all learned
    contrast functions of add_quad, fit on the n context transitions (archive prior)."""
    track = "primary"
    method = "span"

    def __init__(self, add_quad):
        self.model = add_quad

    @torch.no_grad()
    def shot(self, pt, n):
        E, T, C = pt.E, pt.Tn, CONTEXT_SIZE
        hc = self.model.parts(*pt.ctx_flat())                   # [E,T*C,nb,d]
        nb, d = hc.shape[-2:]
        hc = hc.view(E, T, C, nb, d)
        M = pt.mask(n).float()[..., None, None]
        G = (hc[..., 1:, :] * M).permute(0, 1, 2, 4, 3).reshape(E, T, C * d, nb - 1)
        r = ((pt.cy - hc[..., 0, :]) * M[..., 0]).reshape(E, T, C * d, 1)
        var = .05 ** 2 + .02 ** 2
        eye = torch.eye(nb - 1, device=pt.device)
        w = torch.linalg.solve(G.mT @ G / var + eye / .25, G.mT @ r / var)[..., 0]   # [E,T,nb-1]
        hq = self.model.parts(pt.x, pt.xq, pt.u)                 # [E,Q,nb,d]
        preds = hq[:, None, :, 0] + torch.einsum("etj,eqjd->etqd", w, hq[:, :, 1:])
        return preds, None, {}


# ----------------------------------------------------------------- composition rules

@torch.no_grad()
def rule_predictions(head, pt: PanelTensors, n_orders=24, seed=0):
    """Joint, same-head sum and same-head chain (every order up to n_orders) on one
    checkpoint. Returns dict of [E,T,Q,d] (chain: [O,E,T,Q,d] with per-task order lists)."""
    p = head.parts(pt.x, pt.xq, pt.u)
    E, T, k = pt.lam.shape
    joint, ssum, chains, f0 = [], [], [], head.nominal(p)
    rng = np.random.default_rng(seed)
    for t in range(T):
        lam = pt.lam[:, t:t + 1].expand(-1, pt.Q, -1)
        joint.append(head.apply(p, lam))
        sing = head.singles(p, lam)                         # [E,Q,k,d]
        ssum.append(f0 + (sing - f0.unsqueeze(-2)).sum(-2))
        # orders over each seed's own active factors (task lists may differ per seed);
        # every seed has the same edit count at task t, so the order index is shared
        acts = [[j for j in range(k) if float(pt.lam[e, t, j]) != 0] for e in range(E)]
        n_all = math.factorial(len(acts[0]))
        pick = list(range(n_all)) if n_all <= n_orders else sorted(rng.choice(n_all, n_orders, replace=False).tolist())
        per_seed = [[o for i, o in enumerate(itertools.permutations(a)) if i in set(pick)] for a in acts]
        preds = []
        for oi in range(len(pick)):
            if all(per_seed[e][oi] == per_seed[0][oi] for e in range(E)):
                preds.append(head.chain(p, lam, list(per_seed[0][oi])))
            else:
                preds.append(torch.cat([head.chain(tuple(a[e:e + 1] for a in p), lam[e:e + 1], list(per_seed[e][oi]))
                                        for e in range(E)]))
        chains.append(preds)
    return dict(joint=torch.stack(joint, 1), same_sum=torch.stack(ssum, 1), chains=chains, f0=f0)


@torch.no_grad()
def interaction_diagnostics(head, pt: PanelTensors):
    """FP64 recomposition check and the two privileged oracle columns."""
    p = head.parts(pt.x, pt.xq, pt.u)
    p64 = tuple(a.double() for a in p)
    E, T, k = pt.lam.shape
    out = dict(recompose_err=[], exact_sum=[], exact_singles_op=[])
    for t in range(T):
        lam = pt.lam[:, t:t + 1].expand(-1, pt.Q, -1).double()
        full = head.apply(p64, lam)
        f0 = p64[0][..., 0, :]
        sing = head.singles(p64, lam)
        rec = head.compose(f0, sing - f0.unsqueeze(-2), p64, lam)
        out["recompose_err"].append((rec - full).abs().amax((-1, -2)))          # [E]
        ex0 = pt.f0.double()
        exs = pt.singles[:, t].double().permute(0, 2, 1, 3)                     # [E,Q,k,d]
        eff = exs - ex0.unsqueeze(-2)
        out["exact_sum"].append(ex0 + eff.sum(-2))
        out["exact_singles_op"].append(head.compose(ex0, eff, p64, lam))
    return {kk: torch.stack(v, 1) for kk, v in out.items()}
