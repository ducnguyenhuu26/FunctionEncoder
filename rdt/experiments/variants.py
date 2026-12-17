"""Experiments that change the training data: E3 (levels at equal label budget, plus the
exact cover panel), E4 (extra combination tasks, the only place besides E5 where
combinations are trained on) and E5 (mass x gravity repair term)."""
from __future__ import annotations

import csv
import itertools

import numpy as np

from ..config import plan
from ..envs import make_env
from ..evaluate import Recorder, evaluate_zero, panel_tensors
from ..methods import load_tuning
from ..rng import stream
from ..tasks import _task, combo_extra_tasks, e3_tasks, e5_tasks, manifest_tasks, pair_tags
from .common import Ctx, write_records
from .group_a import fit

E3_LEVEL_SETS = {"one": (0.5,), "two": (-0.5, 0.5), "four": tuple(plan()["train"])}


# ----------------------------------------------------------------------------- E3

def e3(ctx: Ctx, env: str, heads=("psd_v2", "lft"), sets=("one", "two", "four")):
    """Same total number of labelled transitions; evaluation at +0.5 only (seen by all)."""
    ctx.guard("e3")
    rec = Recorder()
    for name in sets:
        lv = E3_LEVEL_SETS[name]
        if name == "four":
            cfg = ctx.config(env)                     # identical data to the main run (4N per factor)
        else:
            cfg = ctx.config(env, tag="e3", level_set=lv, equal_label_budget=True)
        sr = fit(ctx, env, heads, cfg=cfg)
        pt = panel_tensors(sr, "e3", e3_tasks(env, sr.env.k, 0.5))
        sub = Recorder()
        evaluate_zero(sr, "e3", pt, list(heads), sub, heads_for_rules=heads, diagnostics=False)
        for r in sub.rows:
            r["method"] = f"{r['method']}@levels={name}"
        for r in sub.diags:
            r["method"] = f"{r['method']}@levels={name}"
        rec.rows += sub.rows
        rec.diags += sub.diags
    return write_records(rec, ctx.records("e3", env))


def cover(env_name: str, out_csv, n_states=12, n_targets=16, W=24, seed=0):
    """Training-free panel (port of pilots/cover.py): exact instantaneous accelerations and
    minimum-norm operators; probing richness reduced by levels and by actuators excited."""
    import mujoco
    e = make_env(env_name)
    k, n = e.k, e.nv
    r = np.random.default_rng(seed)
    Q, V, U = [np.asarray(z) for z in e.sample(r, 400)][:3]
    S = np.asarray(e.f(Q, V, U, np.zeros(k))).std(0) + 1e-6
    new = plan()["new"]
    rows = []

    def parts(m, q, VV, UU):
        d = mujoco.MjData(m)
        M = np.zeros((m.nv, m.nv))
        F = []
        for v, u in zip(VV, UU):
            d.qpos[:] = q
            d.qvel[:] = v
            d.ctrl[:] = u
            mujoco.mj_forward(m, d)
            F.append(d.qfrc_smooth.copy())
        mujoco.mj_fullM(m, M, d.qM)
        return M, np.array(F)

    for mode, vals in (("none", [0]), ("levels", [1, 2]), ("act", [0, 1, 2])):
        for val in vals:
            LV = [-.5, -.25, .25, .5] if mode != "levels" else [.5, -.5][:val]
            num = den = 0.0
            rk = []
            for i in range(n_states):
                q = Q[i]
                vv = V[r.integers(400, size=W)]
                uu = U[r.integers(400, size=W)].copy()
                if mode == "act":
                    uu[:, val:] = 0
                    vv = np.repeat(vv[:1], W, 0)

                def f(lam, a=vv, b=uu):
                    M, F = parts(e.model(1 + np.asarray(lam)), q, a, b)
                    return np.linalg.solve(M, F.T).T / S

                f0 = f(np.zeros(k))
                I = np.eye(k)
                A, bb = [], []
                for j in range(k):
                    Fs = [f(t * I[j]) for t in LV]
                    Df = [(x - f0) / t for x, t in zip(Fs, LV)]
                    if len(LV) > 1:
                        X = np.concatenate([Fs[a] - Fs[0] for a in range(1, len(LV))])
                        Yy = np.concatenate([Df[0] - Df[a] for a in range(1, len(LV))])
                    else:
                        X, Yy = np.zeros((1, n)), np.zeros((1, n))
                    Aj = (np.linalg.pinv(X, rcond=1e-7) @ Yy).T if np.abs(X).max() > 1e-9 else np.zeros((n, n))
                    rk.append(np.linalg.matrix_rank(X, tol=1e-7 * max(1, np.abs(X).max())))
                    A.append(Aj)
                    bb.append(Df[0] + Fs[0] @ Aj.T)
                for _ in range(n_targets):
                    lam = np.zeros(k)
                    js = r.choice(k, min(3, k), replace=False)
                    lam[js] = r.choice(new, len(js))
                    t = f(lam)
                    z = np.linalg.solve(np.eye(n) + np.tensordot(lam, np.array(A), 1),
                                        (f0 + np.tensordot(lam, np.array(bb), 1)).T).T
                    num += ((z - t) ** 2).sum()
                    den += ((t - f0) ** 2).sum()
            rows.append(dict(env=env_name, mode=mode, value=val, rank_per_factor=list(np.reshape(rk, (-1, k)).mean(0)),
                             relative_error=float(np.sqrt(num / den))))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ----------------------------------------------------------------------------- E4

def e4(ctx: Ctx, env: str, Ms=(0, 4, 16, 64), methods=("ctx", "ctx_spd"), ours=None, split="test"):
    """ctx and ctx_spd get M random combination tasks at training levels with a fixed
    extra budget of 4N labels; ours gets none (horizontal line) plus one fairness curve
    with the same extra data."""
    ctx.guard(split)
    ours = ours or ctx.selected()
    tasks = manifest_tasks(env, split)
    rec = Recorder()
    k = make_env(env).k
    for M in Ms:
        cfg = ctx.config(env) if M == 0 else ctx.config(env, tag="e4", extra_combos=M)
        for s in cfg.seeds:   # test descriptors are never among the extra tasks
            extra = {tuple(np.round(x, 6)) for x in combo_extra_tasks(k, M, s, cfg.levels())}
            assert not extra & {tuple(np.round(t["lam"], 6)) for t in tasks}
        ms = list(methods) + [ours]
        sr = fit(ctx, env, ms, cfg=cfg)
        pt = panel_tensors(sr, split, tasks)
        sub = Recorder()
        evaluate_zero(sr, split, pt, ms, sub, diagnostics=False)
        for r in sub.rows:
            r["method"] = f"{r['method']}@M={M}"
        rec.rows += sub.rows
    return write_records(rec, ctx.records("e4", env, split))


# ----------------------------------------------------------------------------- E5

def e5_pair_targets(env: str, params, pair):
    """The pair alone at new levels (the 'four unseen pairs' of the exact check, all 16)."""
    k = len(params)
    a, b = params.index(pair[0]), params.index(pair[1])
    out = []
    for x, y in itertools.product(plan()["new"], repeat=2):
        lam = np.zeros(k)
        lam[a], lam[b] = x, y
        t = _task(env, "e5pair", lam, "new", stratum="pair_only")
        out.append(t)
    return out


def e5(ctx: Ctx, env="Quad3D", pair=("mass_only", "gravity"), rs=(0, 1, 2, 4)):
    """Repair term lam_a lam_b b_ab trained with r pair tasks. Targets tagged by factor
    name (inertia_only is not mass). Run on Quad3D (gravity), on fixed-gravity data as a
    negative control (pair mass_only x gear on Quad3D_fixg, which has no gravity factor),
    and on Swimmer, a case without a simple repair."""
    ctx.guard("e5")
    params = make_env(env).params
    rec = Recorder()

    def tasks_for(seed):
        ts = e5_tasks(env, params, seed) + e5_pair_targets(env, params, pair)
        for t in ts:
            tg = pair_tags(params, t["lam"])
            has_pair = all(t["lam"][params.index(p)] != 0 for p in pair)
            t["stratum"] = f"{t['stratum']}:{'pair' if has_pair else 'nopair'}:{'mxg' if tg['mxg'] else 'nomxg'}"
        return ts

    base = ctx.config(env)
    sr0 = fit(ctx, env, ["psd_v2"], cfg=base)
    pt = panel_tensors(sr0, "e5", tasks_for)
    sub = Recorder()
    evaluate_zero(sr0, "e5", pt, ["psd_v2"], sub, diagnostics=False)
    rec.rows += sub.rows
    for r in rs:
        cfg = ctx.config(env, tag="e5", pair_tasks=r, pair=tuple(pair)) if r else ctx.config(env, tag="e5", pair=tuple(pair))
        sr = fit(ctx, env, ["psd_v2_pair"], cfg=cfg)
        pt = panel_tensors(sr, "e5", tasks_for)
        sub = Recorder()
        evaluate_zero(sr, "e5", pt, ["psd_v2_pair"], sub, diagnostics=False)
        for row in sub.rows:
            row["method"] = f"psd_v2_pair@r={r}"
        rec.rows += sub.rows
    return write_records(rec, ctx.records("e5", f"{env}_{pair[0]}x{pair[1]}"))


E5_RUNS = (("Quad3D", ("mass_only", "gravity")),           # the broken law
           ("Quad3D_fixg", ("mass_only", "gear")),          # negative control, fixed gravity
           ("Swimmer", ("root_mass", "viscosity")))         # no simple repair expected
