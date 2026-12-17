"""Aggregates and paired seed statistics (PROTOCOL.md).

* weighted primary score per seed: sum_t w_t RMSE_t over the manifest split (weights sum to 1);
* strata scores (uniform within stratum), weighted mean of the worst 10% of task error
  mass per seed (boundary weight split), worst seed;
* paired seed bootstrap with all 5^5 ordered draws, linear interpolated 2.5/97.5% —
  the same function as checks/protocol.py (imported, not re-implemented);
* leave-one-seed-out sensitivity.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .tasks import _protocol


def paired(diffs):
    return _protocol().paired(list(diffs))


def weighted_score(rows, weights=None):
    """rows: records of one (env, seed, method, mode, n_ctx). Returns sum w * rmse, or nan
    if any cell is missing, failed or nonfinite (incomplete panels are never averaged)."""
    tot, wsum = 0.0, 0.0
    for r in rows:
        w = float(r["weight"]) if weights is None else weights[r["task_id"]]
        v = float(r["rmse"])
        if r["status"] != "ok" or not math.isfinite(v):
            return float("nan")
        tot += w * v
        wsum += w
    if abs(wsum - 1) > 1e-9:
        return float("nan")
    return tot


def tail_mass(rows, frac=0.10):
    """Weighted mean of the worst ``frac`` of task error mass (by weight)."""
    items = sorted(((float(r["rmse"]), float(r["weight"])) for r in rows), reverse=True)
    if any(not math.isfinite(v) for v, _ in items):
        return float("nan")
    need, acc, tot = frac, 0.0, 0.0
    for v, w in items:
        take = min(w, need - acc)
        if take <= 0:
            break
        tot += take * v
        acc += take
    return tot / frac


def group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def seed_scores(rows, env, method, mode="zero", n_ctx=0, split="test"):
    sel = [r for r in rows if r["env"] == env and r["method"] == method and r["mode"] == mode
           and int(r["n_ctx"]) == int(n_ctx) and r["split"] == split]
    by = group(sel, ["seed"])
    return {int(s[0]): weighted_score(v) for s, v in by.items()}


def summarize(rows, env, method, mode="zero", n_ctx=0, split="test"):
    sc = seed_scores(rows, env, method, mode, n_ctx, split)
    vals = [sc[s] for s in sorted(sc)]
    sel = [r for r in rows if r["env"] == env and r["method"] == method and r["mode"] == mode
           and int(r["n_ctx"]) == int(n_ctx) and r["split"] == split]
    strata = {}
    for (seed, st), v in group(sel, ["seed", "stratum"]).items():
        if all(x["status"] == "ok" for x in v):
            strata.setdefault(st, {})[int(seed)] = sum(float(x["rmse"]) for x in v) / len(v)
        else:
            strata.setdefault(st, {})[int(seed)] = float("nan")
    tails = {int(s[0]): tail_mass(v) for s, v in group(sel, ["seed"]).items()}
    finite = [v for v in vals if math.isfinite(v)]
    return dict(env=env, method=method, mode=mode, n_ctx=n_ctx, split=split, seeds=sc,
                mean=statistics.mean(finite) if len(finite) == len(vals) and vals else float("nan"),
                sd=statistics.stdev(finite) if len(finite) == len(vals) and len(vals) > 1 else float("nan"),
                worst_seed=max(vals) if finite and len(finite) == len(vals) else float("nan"),
                strata={k: dict(by_seed=v, mean=statistics.mean(v.values())) for k, v in strata.items()},
                tail10={s: v for s, v in tails.items()},
                complete=len(finite) == len(vals) and len(vals) > 0)


def contrast(rows, env, a, b, mode="zero", n_ctx=0, split="test"):
    """Paired seed differences a - b, bootstrap interval, leave-one-seed-out means."""
    sa, sb = seed_scores(rows, env, a, mode, n_ctx, split), seed_scores(rows, env, b, mode, n_ctx, split)
    seeds = sorted(set(sa) & set(sb))
    missing = sorted(set(sa) ^ set(sb))
    diffs = [sa[s] - sb[s] for s in seeds]
    if missing or not diffs or any(not math.isfinite(x) for x in diffs):
        return dict(env=env, a=a, b=b, complete=False, missing=missing, diffs=diffs)
    ci = paired(diffs)
    loso = {s: statistics.mean([d for t, d in zip(seeds, diffs) if t != s]) for s in seeds}
    return dict(env=env, a=a, b=b, complete=True, seeds=seeds, diffs=diffs, mean=ci["mean"], lo=ci["lo"],
                hi=ci["hi"], loso=loso, a_wins=ci["hi"] < 0, b_wins=ci["lo"] > 0)
