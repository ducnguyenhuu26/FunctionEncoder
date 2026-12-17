"""E6: open-loop rollouts of 1, 5, 10, 25 and 50 steps on E1 targets.

Every method sees the same initial states (the first R query states of the test panel)
and the same keyed control sequence. A model step is v+ = v + dt * S * yhat(x, u, lam),
q+ = the simulator's own position update from (q, v+). Normalized state error divides by
the training state SD per coordinate. A rollout diverges when its state is nonfinite or
its normalized error exceeds DIVERGE; diverged rollouts stay in the count with the capped
error DIVERGE and are reported as a fraction.
"""
from __future__ import annotations

import csv
import itertools

import numpy as np
import torch

from ..data import load_panel
from ..methods import load_tuning, obtain
from ..rng import stream
from ..tasks import manifest_tasks
from .common import Ctx
from .group_a import fit

HORIZONS = (1, 5, 10, 25, 50)
DIVERGE = 10.0


def chain_orders(k, n_orders=24, seed=0):
    perms = list(itertools.permutations(range(k)))
    if len(perms) <= n_orders:
        return perms
    r = np.random.default_rng(seed)
    return [perms[i] for i in sorted(r.choice(len(perms), n_orders, replace=False))]


def model_fns(sr, methods, head_name, tuned, n_orders=24):
    """name -> list of callables (x, xq, u, lam) -> normalized y [E,B,d]. A chain entry has
    one callable per order (zero-descriptor steps are identities, so orders over all k
    factors induce the orders over the active ones)."""
    fns = {}
    for m in methods:
        if m in ("same_sum", "same_chain"):
            head = obtain(sr, head_name, tuned)
            if m == "same_sum":
                def f(x, xq, u, lam, head=head):
                    p = head.parts(x, xq, u)
                    f0 = head.nominal(p)
                    return f0 + (head.singles(p, lam) - f0.unsqueeze(-2)).sum(-2)
                fns[f"same_sum:{head_name}"] = [f]
            else:
                fns[f"same_chain:{head_name}"] = [
                    (lambda x, xq, u, lam, head=head, o=o: head.chain(head.parts(x, xq, u), lam, list(o)))
                    for o in chain_orders(sr.env.k, n_orders)]
        else:
            model = obtain(sr, m, tuned)
            fns[m] = [lambda x, xq, u, lam, model=model: model.apply(model.parts(x, xq, u), lam)]
    return fns


def true_rollout(env, lams, Q0, V0, U):
    """lams [B,k], U [B,H,m] -> q [B,H,nq], v [B,H,nv]."""
    if hasattr(env, "roll"):
        return env.roll([env.model(1 + l) for l in lams], Q0, V0, U)
    q, v = Q0.copy(), V0.copy()
    qs, vs = [], []
    for h in range(U.shape[1]):
        q1 = np.empty_like(q)
        v1 = np.empty_like(v)
        for i in range(len(q)):
            a, b = env.step(q[i:i + 1], v[i:i + 1], U[i:i + 1, h], lams[i])
            q1[i], v1[i] = a[0], b[0]
        q, v = q1, v1
        qs.append(q)
        vs.append(v)
    return np.stack(qs, 1), np.stack(vs, 1)


def e6(ctx: Ctx, env: str, split="test", R=16, methods=None, head=None, n_orders=24):
    ctx.guard(split)
    sr = ctx.run(ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    head = head or ctx.selected()
    methods = methods or [head, "same_sum", "same_chain", "ctx", "ctx_spd"]
    fit(ctx, env, [m for m in methods if m not in ("same_sum", "same_chain")] + [head])
    e, dev = sr.env, sr.device
    H = max(HORIZONS)
    tasks = manifest_tasks(env, split)
    T, k = len(tasks), e.k
    lam_np = np.array([t["lam"] for t in tasks])
    rows = []
    fns = model_fns(sr, methods, head, tuned, n_orders)
    seeds, E = sr.cfg.seeds, len(sr.cfg.seeds)
    B = T * R
    lamB = np.repeat(lam_np, R, 0)
    QB, VB, UB, QT, VT, SQ, SV, OK = [], [], [], [], [], [], [], []
    for seed, sd in zip(seeds, sr.sds):
        panel = load_panel(env, seed, split, tasks)
        U = stream(seed, "e6", "controls").uniform(e.cr[:, 0], e.cr[:, 1], (R, H, e.m))
        QB.append(np.tile(panel.q[:R], (T, 1)))
        VB.append(np.tile(panel.v[:R], (T, 1)))
        UB.append(np.tile(U, (T, 1, 1)))
        qt, vt = true_rollout(e, lamB, QB[-1], VB[-1], UB[-1])
        QT.append(qt)
        VT.append(vt)
        OK.append(np.isfinite(qt).all((1, 2)) & np.isfinite(vt).all((1, 2)))
        SQ.append(sd.q[:sd.n_base].std(0) + 1e-6)
        SV.append(sd.v[:sd.n_base].std(0) + 1e-6)
    lamT = torch.as_tensor(lamB, dtype=torch.float32, device=dev)[None].expand(E, B, k)
    S = torch.as_tensor(np.stack([sc.S for sc in sr.scales]), dtype=torch.float32, device=dev)[:, None]
    for name, flist in fns.items():
        errs = np.zeros((len(flist), E, B, len(HORIZONS)))
        div = np.zeros((len(flist), E, B, len(HORIZONS)), bool)
        for oi, fn in enumerate(flist):
            q, v = [x.copy() for x in QB], [x.copy() for x in VB]
            dead = np.zeros((E, B), bool)
            hi = 0
            for h in range(H):
                x = torch.as_tensor(np.stack([sc.x(e, q[i], v[i]) for i, sc in enumerate(sr.scales)]), device=dev)
                xq = torch.as_tensor(np.stack([sc.xq(e, q[i]) for i, sc in enumerate(sr.scales)]), device=dev)
                u = torch.as_tensor(np.stack([ub[:, h] for ub in UB]), dtype=torch.float32, device=dev)
                with torch.no_grad():
                    a_ = (fn(x, xq, u, lamT) * S).double().cpu().numpy()
                for i in range(E):
                    v1 = v[i] + e.dt * a_[i]
                    bad = ~np.isfinite(v1).all(1) | (np.abs(np.nan_to_num(v1, nan=1e9)) > 1e6).any(1)
                    v1 = np.where(bad[:, None], 0.0, v1)
                    q[i], v[i] = e.integrate(q[i], v1), v1
                    err = np.sqrt((((q[i] - QT[i][:, h]) / SQ[i]) ** 2).mean(1) / 2 +
                                  (((v[i] - VT[i][:, h]) / SV[i]) ** 2).mean(1) / 2)
                    dead[i] |= bad | ~np.isfinite(err) | (err > DIVERGE)
                    if h + 1 in HORIZONS:
                        errs[oi, i, :, hi] = np.where(dead[i], DIVERGE, err)
                        div[oi, i, :, hi] = dead[i]
                if h + 1 in HORIZONS:
                    hi += 1
        for i, seed in enumerate(seeds):
            for b in range(B):
                t, r = divmod(b, R)
                for hi, hz in enumerate(HORIZONS):
                    rows.append(dict(env=env, split=split, seed=seed, method=name, task_id=tasks[t]["task_id"],
                                     stratum=tasks[t]["stratum"], weight=tasks[t]["weight"], rollout=r, horizon=hz,
                                     n_orders=len(flist), error=float(errs[:, i, b, hi].mean()),
                                     diverged_frac=float(div[:, i, b, hi].mean()),
                                     status="ok" if OK[i][b] else "invalid_panel"))
    out = ctx.records("e6", env, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out
