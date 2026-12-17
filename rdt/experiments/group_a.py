"""Fitting, axis tuning, DEV selection, and the known-descriptor experiments E1, E2, E9 plus
secondary and boundary panels. Group B (E8) lives here too because it shares the panels."""
from __future__ import annotations

import json
import time
import traceback

import numpy as np
import torch

from ..config import MAIN_SYSTEMS, plan, sha256_file
from ..envs import make_env
from ..evaluate import Recorder, evaluate_shot, evaluate_zero, panel_tensors
from ..methods import load_tuning, obtain, parse, tuning_candidates, tuning_path, FE_SMALL_GRID
from ..models import HEADS
from ..protocol import export_dev, freeze, gate
from ..rng import stream
from ..tasks import axis_tasks, e2_tasks, manifest_tasks, pair_tags, secondary_tasks
from .common import Ctx, envs_of, group_a_methods, write_records

BOX_LO = plan()["gn_box"][0]


def group_b_methods(k: int, tuned: dict) -> list[str]:
    small = tuned.get("fe_small", {}).get("n_basis")
    fe = ["fe_b100"] + ([f"fe_b{small}"] if small else [])
    return list(HEADS) + ["add_quad", "ctx", "ctx_spd", f"camel_r{k}", f"camel_r{2 * k}"] + fe + \
        ["maml1", "maml5", "transformer", "split_search", "span"]


# ----------------------------------------------------------------------------- fitting

def fit(ctx: Ctx, env: str, methods, cfg=None):
    """Train every method (idempotent: existing final checkpoints of the same config are
    reused). A failed fit is logged in failures.json and stays visible in every table."""
    sr = ctx.run(cfg or ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    fails = {}
    for m in methods:
        src = {"split_search": "psd_v2", "span": "add_quad"}.get(m, m)
        t0 = time.time()
        try:
            obtain(sr, src, tuned, train=True)
            ctx.log(f"[fit] {env} {m} ok {time.time() - t0:.0f}s")
        except Exception as exc:  # noqa: BLE001  (record and continue; never drop a system)
            fails[m] = dict(error=repr(exc), trace=traceback.format_exc())
            ctx.log(f"[fit] {env} {m} FAILED: {exc!r}")
    if fails:
        p = ctx.tag_root / "failures" / f"{env}_{sr.cfg.hash()}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(fails)
        p.write_text(json.dumps(old, indent=1))
    return sr


# ----------------------------------------------------------------------------- tuning

def tune(ctx: Ctx, env: str, methods):
    """Axis validation (single changes at new levels, never combinations). External methods
    get their upstream default and at most two extra learning rates; FE gets one smaller
    basis count. Writes tuning/<env>.json; later fits read the choice."""
    sr = ctx.run(ctx.config(env))
    k = sr.env.k
    tasks = axis_tasks(env, k)
    pt = panel_tensors(sr, "axis", tasks)
    out = json.loads(tuning_path(ctx.tag_root, env).read_text()) if tuning_path(ctx.tag_root, env).exists() \
        else dict(chosen={}, scores={})
    shots = tuple(plan()["shots"])

    def score(rec):
        v = [float(r["rmse"]) for r in rec.rows]
        return float(np.mean(v)) if v and all(np.isfinite(v)) else float("inf")

    for m in methods:
        kind, base, kw = parse(m) if m != "fe_small" else ("host", "fe", {})
        cands = tuning_candidates(m) if m != "fe_small" else [dict(n_basis=n) for n in FE_SMALL_GRID]
        if len(cands) < 2:
            continue
        res = []
        for c in cands:
            tuned = {m: c} if m != "fe_small" else {}
            mid = m if m != "fe_small" else f"fe_b{c['n_basis']}"
            try:
                obtain(sr, mid, tuned, train=True)
                rec = Recorder()
                if kind in ("camel",) or kind == "host":
                    evaluate_shot(sr, "axis", pt, [mid], rec, shots=shots, tuned=tuned)
                else:
                    evaluate_zero(sr, "axis", pt, [mid], rec, tuned=tuned, diagnostics=False)
                res.append((score(rec), c))
            except Exception as exc:  # noqa: BLE001
                ctx.log(f"[tune] {env} {m} {c} failed: {exc!r}")
                res.append((float("inf"), c))
        best = min(res, key=lambda z: z[0])
        out["scores"][m] = [dict(score=s, kw=c) for s, c in res]
        out["chosen"][m] = best[1]
        ctx.log(f"[tune] {env} {m}: chose {best[1]} (axis RMSE {best[0]:.4f})")
    p = tuning_path(ctx.tag_root, env)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- DEV and gate

def dev(ctx: Ctx, env: str):
    sr = fit(ctx, env, HEADS)
    pt = panel_tensors(sr, "dev", manifest_tasks(env, "dev"))
    rec = Recorder()
    evaluate_zero(sr, "dev", pt, list(HEADS), rec)
    return write_records(rec, ctx.records("dev", env), meta=sr.record())


def gate_and_freeze(ctx: Ctx, envs=MAIN_SYSTEMS, do_freeze=True):
    paths = [ctx.records("dev", e) for e in envs]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing dev records: {missing}")
    dev_csv = ctx.tag_root / "DEV.csv"
    n = export_dev(paths, dev_csv)
    ctx.log(f"[gate] DEV.csv rows: {n}")
    sel = gate(dev_csv)
    (ctx.tag_root / "selection.json").write_text(json.dumps(sel, indent=2))
    ctx.log(f"[gate] survivor {sel['survivor']}, selected {sel['selected']}")
    if not do_freeze:
        return sel
    fits, data = {}, {}
    for e in envs:
        sr = ctx.run(ctx.config(e))
        data[e] = {str(sd.seed): sd.hash() for sd in sr.sds}
        for h in HEADS:
            fp = sr.run_dir(h) / "final.pt"
            fits[f"{e}/{h}"] = sha256_file(fp)
    return freeze(sel, dev_csv, fits, data, ctx.freeze_path)


# ----------------------------------------------------------------------------- E1

def e1(ctx: Ctx, env: str, split="test", methods=None):
    ctx.guard(split)
    sr = ctx.run(ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    methods = methods or group_a_methods(sr.env.k)
    fit(ctx, env, methods)
    pt = panel_tensors(sr, split, manifest_tasks(env, split))
    rec = Recorder()
    evaluate_zero(sr, split, pt, methods, rec, heads_for_rules=HEADS, tuned=tuned)
    return write_records(rec, ctx.records("e1", env, split), meta=sr.record())


# ----------------------------------------------------------------------------- E2

def e2(ctx: Ctx, env: str):
    """Joint vs same-head sum vs same-head chain on one checkpoint, edits 1..k."""
    ctx.guard("e2")
    sr = fit(ctx, env, HEADS)
    pt = panel_tensors(sr, "e2", e2_tasks(env, sr.env.k))
    rec = Recorder()
    evaluate_zero(sr, "e2", pt, list(HEADS), rec, heads_for_rules=HEADS)
    return write_records(rec, ctx.records("e2", env), meta=sr.record())


# ----------------------------------------------------------------------------- E8

def e8(ctx: Ctx, env: str, split="test", methods=None, shots=None):
    ctx.guard(split)
    sr = ctx.run(ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    methods = methods or group_b_methods(sr.env.k, tuned)
    fit(ctx, env, methods)
    pt = panel_tensors(sr, split, manifest_tasks(env, split))
    rec = Recorder()
    evaluate_shot(sr, split, pt, methods, rec, shots=tuple(shots or plan()["shots"]), tuned=tuned)
    return write_records(rec, ctx.records("e8", env, split), meta=sr.record())


# ----------------------------------------------------------------------------- E9

def wrong_descriptor(lam: torch.Tensor, seeds, tasks_by_seed, a: float) -> torch.Tensor:
    """lam [E,T,k] + U[-a,a] on every coordinate, keyed by (seed, task, a); clipped to the
    inference box's lower end so multipliers stay positive."""
    out = lam.clone()
    for e, s in enumerate(seeds):
        for t, task in enumerate(tasks_by_seed[e]):
            eps = stream(int(s), "e9", "eps", f"{a:.3f}", task["task_id"]).uniform(-a, a, size=lam.shape[-1])
            out[e, t] = (lam[e, t] + torch.as_tensor(eps, dtype=lam.dtype, device=lam.device)).clamp_min(BOX_LO)
    return out


def e9(ctx: Ctx, env: str, split="test", amps=(0.05, 0.1, 0.2), methods=None):
    ctx.guard(split)
    sr = ctx.run(ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    methods = methods or [m for m in group_a_methods(sr.env.k)]
    fit(ctx, env, methods)
    pt = panel_tensors(sr, split, manifest_tasks(env, split))
    rec = Recorder()
    for a in amps:
        lam = wrong_descriptor(pt.lam, sr.cfg.seeds, [p.tasks for p in pt.panels], a)
        evaluate_zero(sr, split, pt, methods, rec, lam=lam, mode=f"wrong{a:g}", tuned=tuned, diagnostics=False)
    # the n = 5 inference reference is E8 (same panel, mode nshot, n_ctx 5)
    return write_records(rec, ctx.records("e9", env, split), meta=sr.record())


# ----------------------------------------------------------------------------- secondary / boundary

def _tagged_secondary(env_name, params, k, seed):
    ts = secondary_tasks(env_name, k, seed)
    for t in ts:
        tags = pair_tags(params, t["lam"])
        t["stratum"] = f"{t['regime']}:{t['stratum']}" + (":mxg" if tags["mxg"] else "") + \
                       (":gravity" if tags["gravity"] else "")
    return ts


def secondary(ctx: Ctx, env: str, methods=None, with_axis=True):
    """Secondary tests (never decide the head): single-axis fit, 2 edits, seen levels and
    new levels, 30 uniform tasks per edit count per regime and seed; plus the axis panel.
    For boundary systems, gravity and mass x gravity tags are named in the stratum."""
    ctx.guard("secondary")
    sr = ctx.run(ctx.config(env))
    tuned = load_tuning(ctx.tag_root, env)
    k, params = sr.env.k, sr.env.params
    methods = methods or group_a_methods(k)
    fit(ctx, env, methods)
    rec = Recorder()
    pt = panel_tensors(sr, "secondary", lambda s: _tagged_secondary(env, params, k, s))
    evaluate_zero(sr, "secondary", pt, methods, rec, heads_for_rules=HEADS, tuned=tuned, diagnostics=False)
    if with_axis:
        pa = panel_tensors(sr, "axis", axis_tasks(env, k))
        evaluate_zero(sr, "axis", pa, methods, rec, tuned=tuned, diagnostics=False)
    return write_records(rec, ctx.records("secondary", env), meta=sr.record())


def boundary(ctx: Ctx, envs=None, methods=None):
    for env in envs or plan()["boundary"]:
        secondary(ctx, env, methods)
