"""Task lists: the fixed manifest (main_new.csv) and keyed generators for the other panels.

A task is a dict with: task_id, lam (tuple, full ordered descriptor), edits, stratum,
weight, split. Task IDs never depend on seed or method order.
"""
from __future__ import annotations

import csv
import importlib.util
import itertools
import json
from functools import lru_cache

import numpy as np

from .config import MANIFEST_PATH, MASS_FACTORS, SPEC, hash_obj, plan
from .rng import stream


@lru_cache(maxsize=1)
def _protocol():
    spec = importlib.util.spec_from_file_location("rdt_spec_protocol", SPEC / "checks" / "protocol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def manifest_rows() -> tuple:
    """Rows of main_new.csv, verified against regeneration from plan.json."""
    rows = _protocol().manifest()  # raises if the file does not match the plan
    with MANIFEST_PATH.open() as f:
        loaded = list(csv.DictReader(f))
    assert len(rows) == len(loaded)
    return tuple(loaded)


def manifest_tasks(env: str, split: str) -> list[dict]:
    out = []
    for r in manifest_rows():
        if r["env"] == env and r["split"] == split:
            out.append(dict(task_id=r["task_id"], lam=tuple(json.loads(r["lam"])), edits=int(r["edits"]),
                            stratum=r["stratum"], weight=float(r["weight"]), split=split, regime="new"))
    if not out:
        raise KeyError(f"no manifest rows for {env}/{split}")
    return out


def _task(env, split, lam, regime, stratum="", weight=float("nan")):
    lam = tuple(float(round(x, 6)) for x in lam)
    tid = hash_obj([plan()["manifest_rng"], env, split, regime, lam], n=20)
    return dict(task_id=tid, lam=lam, edits=int(np.count_nonzero(lam)), stratum=stratum, weight=weight,
                split=split, regime=regime)


def training_tasks(k: int, levels) -> list[np.ndarray]:
    """Nominal, then factor-major single edits at each level (archive order)."""
    out = [np.zeros(k)]
    for j in range(k):
        for t in levels:
            lam = np.zeros(k)
            lam[j] = t
            out.append(lam)
    return out


def axis_tasks(env: str, k: int) -> list[dict]:
    """Axis-validation panel: single changes at the new levels, never combinations."""
    out = []
    for j in range(k):
        for t in plan()["new"]:
            lam = np.zeros(k)
            lam[j] = t
            out.append(_task(env, "axis", lam, "axis", stratum="single"))
    return out


def e2_tasks(env: str, k: int, per_count: int = 32) -> list[dict]:
    """Edit counts 1..k at new levels; all combinations if fewer than per_count.
    Fixed across seeds (seed-independent stream)."""
    new = plan()["new"]
    r = stream(0, "e2", "tasks", env)
    out = []
    for c in range(1, k + 1):
        allc = [(js, vals) for js in itertools.combinations(range(k), c) for vals in itertools.product(new, repeat=c)]
        pick = range(len(allc)) if len(allc) <= per_count else sorted(r.choice(len(allc), per_count, replace=False))
        for i in pick:
            js, vals = allc[i]
            lam = np.zeros(k)
            lam[list(js)] = vals
            out.append(_task(env, "e2", lam, "new", stratum=f"c{c}"))
    return out


def secondary_tasks(env: str, k: int, seed: int, per: int = 30, counts=(2, 3, 4)) -> list[dict]:
    """Archive-style secondary panel: 30 uniform tasks per edit count per regime and seed.
    Regimes: single (1 edit, training levels), seen (training levels), new (new levels)."""
    r = stream(seed, "secondary", "tasks", env)
    out = []
    for regime, c in [("single", 1)] + [(g, c) for g in ("seen", "new") for c in counts]:
        if c > k:
            continue
        lv = plan()["train"] if regime != "new" else plan()["new"]
        for _ in range(per):
            js = r.choice(k, c, replace=False)
            lam = np.zeros(k)
            lam[js] = r.choice(lv, c)
            t = _task(env, f"secondary{seed}", lam, regime, stratum=f"c{c}")
            out.append(t)
    return out


def e3_tasks(env: str, k: int, level: float = 0.5) -> list[dict]:
    """E3: combinations at +0.5 only (a level every model has seen), all supports with
    at least two edits, plus the single edits at +0.5."""
    out = []
    for c in range(1, k + 1):
        for js in itertools.combinations(range(k), c):
            lam = np.zeros(k)
            lam[list(js)] = level
            out.append(_task(env, "e3", lam, "seen", stratum=f"c{c}"))
    return out


def pair_tags(params, lam, pair=("mass", "gravity")) -> dict:
    """Named-factor tags. A mass edit is mass_only, root_mass or limb_mass; inertia_only
    does not count. Returns mass, gravity and the mass x gravity product tag."""
    active = {p for p, x in zip(params, lam) if x != 0}
    mass = bool(active & set(MASS_FACTORS))
    grav = "gravity" in active
    return dict(mass=mass, gravity=grav, mxg=mass and grav)


def pair_train_tasks(params, pair: tuple, r: int, seed: int, levels) -> list[np.ndarray]:
    """E5: r pair tasks with both named factors edited at training levels."""
    k = len(params)
    a, b = params.index(pair[0]), params.index(pair[1])
    g = stream(seed, "e5", "pairs", *pair)
    combos = [(x, y) for x in levels for y in levels]
    idx = g.permutation(len(combos))[:r]
    out = []
    for i in idx:
        lam = np.zeros(k)
        lam[a], lam[b] = combos[i]
        out.append(lam)
    return out


def e5_tasks(env: str, params, seed: int, per: int = 30) -> list[dict]:
    """E5 panel: 3 and 4 edit targets at new levels with and without the mass x gravity
    pair, tagged by factor name (uniform draws, keyed stream)."""
    k = len(params)
    r = stream(seed, "e5", "tasks", env)
    out = []
    for c in (2, 3, 4):
        if c > k:
            continue
        for _ in range(per):
            js = r.choice(k, c, replace=False)
            lam = np.zeros(k)
            lam[js] = r.choice(plan()["new"], c)
            t = _task(env, f"e5_{seed}", lam, "new", stratum=f"c{c}")
            t.update(pair_tags(params, lam))
            out.append(t)
    return out


def combo_extra_tasks(k: int, M: int, seed: int, levels, forbid=()) -> list[np.ndarray]:
    """E4: M random combination tasks (2..k edits) at training levels. Never equal to a
    test descriptor (asserted; test descriptors use new levels)."""
    if M == 0:
        return []
    r = stream(seed, "e4", "tasks")
    forbid = {tuple(np.round(f, 6)) for f in forbid}
    out = []
    while len(out) < M:
        c = int(r.integers(2, k + 1))
        lam = np.zeros(k)
        lam[r.choice(k, c, replace=False)] = r.choice(levels, c)
        if tuple(np.round(lam, 6)) in forbid:
            continue
        out.append(lam)
    return out
