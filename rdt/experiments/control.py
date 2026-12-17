"""E7: torque tracking on ArmPayload_fixg and Arm7 (PROTOCOL.md, control).

Replay fix: an episode is a full candidate tuple (seed, original candidate ID, descriptor,
trajectory coefficients, initial state, time grid) whose every random quantity comes from
a stream keyed by (seed, candidate ID) - never from batch position. Screening keeps the
original IDs; all methods and gains replay exactly the same tuples. Observation noise of
the inference track is keyed by (seed, candidate ID, gain) and is identical for all methods.

Controller (shared by every method, including the simulator oracle): desired acceleration
a* = qdd_d + 2w(qd_d - v) + w^2(q_d - q); the method supplies F (u = 0) and G (affine in u)
in raw units; u = argmin |G u - (a* - F)|^2 with the shared floor 1e-6 * mean diag(G^T G),
then clipped to the actuator range. Nonfinite actions/states are flagged before any
sanitization. A failed episode keeps the archived capped score of 5 rad.
"""
from __future__ import annotations

import csv
import json

import numpy as np
import torch

from ..config import hash_obj, plan
from ..infer import gauss_newton
from ..methods import load_tuning, obtain
from ..rng import stream
from .common import Ctx
from .group_a import fit

GAINS = (2.0, 5.0, 15.0)
STEPS, SWITCH, N_EP, N_CAND = 400, 100, 12, 48
CAP, FLOOR, ORACLE_DU = 5.0, 1e-6, 0.2
SYSTEMS = ("ArmPayload_fixg", "Arm7")


# ----------------------------------------------------------------------------- episodes

def candidate(env, seed: int, cid: int) -> dict:
    """The full replayable tuple of one candidate episode."""
    r = stream(seed, "control", "candidate", cid)
    k, d = env.k, env.nv
    lam = np.zeros(k)
    js = r.choice(k, 3, replace=False)
    lam[js] = r.choice(plan()["new"], 3)
    amp = r.uniform(.3, .8, d) * (1 if d < 7 else .5)
    om, ph, c = r.uniform(1, 2.5, d), r.uniform(0, 2 * np.pi, d), r.uniform(-.6, .6, d)
    q0, v0 = c + amp * np.sin(ph), amp * om * np.cos(ph)
    return dict(seed=seed, cid=cid, lam=lam, A=amp, om=om, ph=ph, c=c, q0=q0, v0=v0, dt=env.dt, steps=STEPS)


def episode_hash(ep: dict) -> str:
    return hash_obj({k: (np.round(v, 12).tolist() if isinstance(v, np.ndarray) else v) for k, v in ep.items()
                     if k not in ("gain",)}, 16)


def desired(ep, t):
    A, om, ph, c = ep["A"], ep["om"], ep["ph"], ep["c"]
    return c + A * np.sin(om * t + ph), A * om * np.cos(om * t + ph), -A * om ** 2 * np.sin(om * t + ph)


# ----------------------------------------------------------------------------- controllers

def solve_u(F, G, ac):
    """F [W,d], G [W,d,m], ac [W,d] (numpy, raw units)."""
    H = np.swapaxes(G, 1, 2) @ G
    H = H + FLOOR * np.trace(H, axis1=1, axis2=2)[:, None, None] / H.shape[-1] * np.eye(H.shape[-1])
    return np.linalg.solve(H, (np.swapaxes(G, 1, 2) @ (ac - F)[..., None]))[..., 0]


def oracle_FG(env, models, q, v):
    W, m = len(q), env.m
    UB = np.concatenate([np.zeros((1, m)), ORACLE_DU * np.eye(m)])
    idx = np.repeat(np.arange(W), m + 1)
    _, v1 = env.step_models([models[i] for i in idx], q[idx], v[idx], np.tile(UB, (W, 1)))
    y = ((v1 - v[idx]) / env.dt).reshape(W, m + 1, -1)
    return y[:, 0], np.swapaxes((y[:, 1:] - y[:, :1]) / ORACLE_DU, 1, 2)


def model_FG(model, sr, q, v, lam):
    """q,v [E,n,*], lam [E,n,k] -> F [E,n,d], G [E,n,d,m] raw units."""
    e, dev = sr.env, sr.device
    E, n = q.shape[:2]
    m = e.m
    x = np.stack([sc.x(e, q[i], v[i]) for i, sc in enumerate(sr.scales)])
    xq = np.stack([sc.xq(e, q[i]) for i, sc in enumerate(sr.scales)])
    rep = lambda z: torch.as_tensor(np.repeat(z, m + 1, 1), device=dev)
    UB = torch.as_tensor(np.tile(np.concatenate([np.zeros((1, m)), np.eye(m)]), (n, 1)), dtype=torch.float32,
                         device=dev)[None].expand(E, -1, -1)
    L = torch.as_tensor(np.repeat(lam, m + 1, 1), dtype=torch.float32, device=dev)
    with torch.no_grad():
        y = model.apply(model.parts(rep(x), rep(xq), UB), L).view(E, n, m + 1, -1)
    S = torch.as_tensor(np.stack([sc.S for sc in sr.scales]), dtype=torch.float32, device=dev)[:, None, None]
    y = (y * S).double().cpu().numpy()
    return y[:, :, 0], np.swapaxes(y[:, :, 1:] - y[:, :, :1], 2, 3)


def infer_from_history(model, sr, hist):
    """hist: list of (q,v,u,y_obs) arrays [E,n,*] (y_obs normalized + noise). GN with
    the model Jacobian, as in Group B."""
    e, dev = sr.env, sr.device
    q, v, u, y = (np.stack(z, 2) for z in zip(*hist))        # [E,n,H,*]
    E, n, Hh = q.shape[:3]
    x = np.stack([sc.x(e, q[i].reshape(n * Hh, -1), v[i].reshape(n * Hh, -1)) for i, sc in enumerate(sr.scales)])
    xq = np.stack([sc.xq(e, q[i].reshape(n * Hh, -1)) for i, sc in enumerate(sr.scales)])
    T = lambda z: torch.as_tensor(z, dtype=torch.float32, device=dev)
    p = model.parts(T(x), T(xq), T(u.reshape(E, n * Hh, -1)))
    k = e.k

    def cb(l):
        L = l.unsqueeze(-2).expand(E, n, Hh, k).reshape(E, n * Hh, k)
        f, J = model.jac(p, L)
        return f.view(E, n, Hh, -1), J.view(E, n, Hh, -1, k)

    with torch.no_grad():
        lam, _, _ = gauss_newton(cb, T(y), torch.ones(E, n, Hh, dtype=torch.bool, device=dev), k, sigma=.05)
    return lam.double().cpu().numpy()


# ----------------------------------------------------------------------------- simulation

def run_episodes(sr, eps, gain, method, model=None, mode="known", obs_sd=0.05):
    """eps: [E][n] episode dicts (n equal across seeds). mode: known | switch_known |
    switch_infer. Returns dict of per-episode metrics and per-step squared position error."""
    env = sr.env
    E, n = len(eps), len(eps[0])
    W = E * n
    flat = [ep for row in eps for ep in row]
    lam_t = np.array([ep["lam"] for ep in flat])
    nominal = np.zeros_like(lam_t)
    m_target = [env.model(1 + l) for l in lam_t]
    m_nom = env.model(np.ones(env.k))
    q = np.array([ep["q0"] for ep in flat])
    v = np.array([ep["v0"] for ep in flat])
    lo, hi = env.cr.T
    sw = mode.startswith("switch")
    cur = nominal.copy() if sw else lam_t.copy()
    se = np.zeros((W, STEPS))
    sat = np.zeros((W, STEPS), bool)
    nonfinite_u = np.zeros(W, int)
    dead = np.zeros(W, bool)
    hist = []
    noise = [stream(ep["seed"], "control", "obs", ep["cid"], gain) for ep in flat]
    S = np.repeat(np.stack([sc.S for sc in sr.scales]), n, 0)
    for t in range(STEPS):
        after = (not sw) or t >= SWITCH
        models = m_target if after else [m_nom] * W
        if sw and t == SWITCH:
            hist = []
            cur = lam_t.copy() if mode == "switch_known" else nominal.copy()
        des = [desired(ep, t * env.dt) for ep in flat]
        qd, vd, ad = (np.array(z) for z in zip(*des))
        ac = ad + 2 * gain * (vd - v) + gain ** 2 * (qd - q)
        if method == "oracle":
            F, G = oracle_FG(env, models, q, v)
        else:
            F, G = model_FG(model, sr, q.reshape(E, n, -1), v.reshape(E, n, -1), cur.reshape(E, n, -1))
            F, G = F.reshape(W, -1), G.reshape(W, *G.shape[2:])
        with np.errstate(all="ignore"):
            u = solve_u(F, G, ac)
        bad_u = ~np.isfinite(u).all(1)
        nonfinite_u += bad_u
        u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
        sat[:, t] = ((u < lo) | (u > hi)).any(1)
        u = np.clip(u, lo, hi)
        q1, v1 = env.step_models(models, q, v, u)
        if mode == "switch_infer" and t >= SWITCH and method != "oracle":
            yobs = (v1 - v) / env.dt / S + obs_sd * np.array([g.standard_normal(env.nv) for g in noise])
            hist.append((q.reshape(E, n, -1), v.reshape(E, n, -1), u.reshape(E, n, -1), yobs.reshape(E, n, -1)))
            hist = hist[-100:]
            if (t - SWITCH + 1) % 10 == 0:
                cur = infer_from_history(model, sr, hist).reshape(W, -1)
        bad = ~np.isfinite(q1).all(1) | (np.abs(np.nan_to_num(q1, nan=99.)).max(1) > 50)
        dead |= bad
        q = np.where(dead[:, None], 0.0, q1)
        v = np.where(dead[:, None], 0.0, v1)
        se[:, t] = np.where(dead, np.nan, ((q - desired_batch(flat, (t + 1) * env.dt)) ** 2).mean(1))
    return dict(se=se, sat=sat, dead=dead, nonfinite_u=nonfinite_u)


def desired_batch(flat, t):
    return np.array([desired(ep, t)[0] for ep in flat])


def summarize(res, lo, hi):
    se, dead = res["se"][:, lo:hi], res["dead"]
    rms = np.sqrt(np.nanmean(se, 1))
    capped = np.where(dead, CAP, np.minimum(CAP, rms))
    return capped, np.where(dead, np.nan, rms)


WINDOWS = {"full": (0, STEPS), "post10": (SWITCH, SWITCH + 10), "post50": (SWITCH, SWITCH + 50),
           "rest": (SWITCH + 50, STEPS)}


def e7(ctx: Ctx, env_name: str, methods=None, n_ep=N_EP, n_cand=N_CAND):
    ctx.guard("e7")
    sr = ctx.run(ctx.config(env_name))
    tuned = load_tuning(ctx.tag_root, env_name)
    sel = ctx.selected()
    methods = methods or list(dict.fromkeys(["oracle", sel, "psd_v2", "lft", "add_quad", "ctx", "ctx_spd"]))
    fit(ctx, env_name, [m for m in methods if m != "oracle"])
    env = sr.env
    seeds = sr.cfg.seeds
    out = ctx.tag_root / "records" / "e7"
    out.mkdir(parents=True, exist_ok=True)
    # screening with the oracle at gain 2, original candidate IDs preserved
    cands = [[candidate(env, s, c) for c in range(n_cand)] for s in seeds]
    scr = run_episodes(sr, cands, 2.0, "oracle")
    sat_share = scr["sat"].mean(1).reshape(len(seeds), n_cand)
    dead = scr["dead"].reshape(len(seeds), n_cand)
    panel_rows, panels = [], {"screened": [], "unscreened": []}
    counts = {}
    for i, s in enumerate(seeds):
        ok = [c for c in range(n_cand) if sat_share[i, c] < .02 and not dead[i, c]]
        counts[s] = len(ok)
        panels["screened"].append([cands[i][c] for c in ok[:n_ep]])
        panels["unscreened"].append([cands[i][c] for c in range(n_ep)])
        for c in range(n_cand):
            panel_rows.append(dict(seed=s, cid=c, lam=json.dumps(cands[i][c]["lam"].tolist()),
                                   episode_hash=episode_hash(cands[i][c]), sat_gain2=float(sat_share[i, c]),
                                   oracle_failed=bool(dead[i, c]), selected=c in ok[:n_ep]))
    _write(out / f"{env_name}_candidates.csv", panel_rows)
    m_ok = min(len(p) for p in panels["screened"])
    if m_ok < n_ep:
        ctx.log(f"[e7] {env_name}: only {m_ok} of {n_ep} candidates qualify in some seed; reporting the screened "
                f"count and the unscreened panel (never filling with rejected cases)")
    panels["screened"] = [p[:m_ok] for p in panels["screened"]]
    rows, traces = [], {}
    for pname, eps in panels.items():
        if not eps[0]:
            continue
        for gain in GAINS:
            for method in methods:
                model = None if method == "oracle" else obtain(sr, method, tuned)
                modes = ("known", "switch_known") + (() if method == "oracle" else ("switch_infer",))
                for mode in modes:
                    res = run_episodes(sr, eps, gain, method, model, mode)
                    traces[f"{pname}/{gain:g}/{method}/{mode}"] = res["se"]
                    flat = [ep for row in eps for ep in row]
                    wins = {"full": WINDOWS["full"]} if mode == "known" else WINDOWS
                    summ = {w: summarize(res, *b) for w, b in wins.items()}
                    for j, ep in enumerate(flat):
                        r = dict(env=env_name, panel=pname, seed=ep["seed"], cid=ep["cid"],
                                 episode_hash=episode_hash(ep), gain=gain, method=method, mode=mode,
                                 failed=bool(res["dead"][j]), nonfinite_actions=int(res["nonfinite_u"][j]),
                                 saturation=float(res["sat"][j].mean()))
                        for w, (cap, unc) in summ.items():
                            r[f"rms_{w}_capped"], r[f"rms_{w}_valid"] = float(cap[j]), float(unc[j])
                        rows.append(r)
                    ctx.log(f"[e7] {env_name} {pname} gain {gain:g} {method} {mode}: capped full RMS "
                            f"{np.mean(summ['full'][0]):.4f}")
    _write(out / f"{env_name}_episodes.csv", rows)
    np.savez_compressed(out / f"{env_name}_traces.npz", **{k.replace("/", "__"): v for k, v in traces.items()})
    (out / f"{env_name}_meta.json").write_text(json.dumps(dict(qualifying=counts, used=m_ok, n_ep=n_ep,
                                                               n_cand=n_cand, methods=methods), indent=1))
    return out


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
