"""Tables from raw records. Canonical IDs only; duplicates are rejected; incomplete or
failed panels are marked, never averaged over an intersection. The selected head is read
from the freeze file, never chosen here.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .config import MAIN_SYSTEMS
from .stats import contrast, summarize

KEY = ("split", "env", "seed", "method", "task_id", "mode", "n_ctx")


def load(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    dup = [k for k, c in Counter(tuple(r[x] for x in KEY) for r in rows).items() if c > 1]
    if dup:
        raise ValueError(f"{len(dup)} duplicate cells, e.g. {dup[0]}")
    return rows


def fmt(x, nd=4):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def table_methods(rows, env, split, mode="zero", n_ctx=0):
    ms = sorted({r["method"] for r in rows if r["env"] == env and r["split"] == split and r["mode"] == mode
                 and int(r["n_ctx"]) == int(n_ctx)})
    out = []
    for m in ms:
        s = summarize(rows, env, m, mode, n_ctx, split)
        track = next(r["track"] for r in rows if r["method"] == m)
        out.append(dict(method=m, track=track, complete=s["complete"], mean=s["mean"], sd=s["sd"],
                        worst_seed=s["worst_seed"], seeds=s["seeds"],
                        strata={k: v["mean"] for k, v in s["strata"].items()},
                        tail10=s["tail10"]))
    return out


def stop_check(rows, envs, heads):
    """BENCHMARK: if joint is not better than same-head sum on the same checkpoint, stop and
    tell the user. Flag when fewer than 3 of 4 systems show joint < sum (interval below 0),
    and hard-flag numerically identical predictions."""
    flags = {}
    for h in heads:
        wins, identical, detail = 0, 0, {}
        for env in envs:
            c = contrast(rows, env, h, f"same_sum:{h}")
            detail[env] = c
            if c.get("complete") and c["hi"] < 0:
                wins += 1
            if c.get("complete") and max(abs(x) for x in c["diffs"]) < 1e-9:
                identical += 1
        flags[h] = dict(joint_beats_sum_on=wins, identical_on=identical, stop=wins < 3 or identical > 0,
                        detail={e: {k: v for k, v in d.items() if k in ("mean", "lo", "hi", "diffs", "complete")}
                                for e, d in detail.items()})
    return flags


def e1_report(root: Path, split="test") -> str:
    root = Path(root)
    sel = json.loads((root / "freeze.json").read_text())["selected"]
    paths = sorted(p for p in (root / "records" / "e1").glob(f"*_{split}.csv") if not p.stem.endswith("_diag"))
    rows = load(paths)
    envs = [e for e in MAIN_SYSTEMS if any(r["env"] == e for r in rows)]
    lines = [f"# E1 ({split}); selected head (frozen): {sel}", ""]
    for env in envs:
        lines += [f"## {env}", "", "| method | track | mean | sd | worst seed | interp | mixed | extra | complete |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for t in table_methods(rows, env, split):
            st = t["strata"]
            lines.append(f"| {t['method']} | {t['track']} | {fmt(t['mean'])} | {fmt(t['sd'])} | {fmt(t['worst_seed'])} | "
                         f"{fmt(st.get('interp'))} | {fmt(st.get('mixed'))} | {fmt(st.get('extra'))} | {t['complete']} |")
        lines += ["", f"Paired contrasts, {sel} minus comparator (5^5 bootstrap, descriptive):", "",
                  "| comparator | mean | 2.5% | 97.5% | seed diffs | leave-one-seed-out |", "|---|---|---|---|---|---|"]
        comps = sorted({r["method"] for r in rows if r["env"] == env and r["track"] == "primary"} - {sel})
        for c in comps:
            ct = contrast(rows, env, sel, c, split=split)
            if not ct["complete"]:
                lines.append(f"| {c} | incomplete | | | {ct.get('missing')} | |")
                continue
            lines.append(f"| {c} | {fmt(ct['mean'])} | {fmt(ct['lo'])} | {fmt(ct['hi'])} | "
                         f"{[round(x, 4) for x in ct['diffs']]} | {{{', '.join(f'{k}: {v:.4f}' for k, v in ct['loso'].items())}}} |")
        lines.append("")
    flags = stop_check(rows, envs, [sel])
    lines += ["## Same-head sum check (BENCHMARK: stop if joint is not better)", "", "```",
              json.dumps(flags, indent=1, default=float), "```"]
    if any(f["stop"] for f in flags.values()):
        lines.insert(1, "**STOP: joint does not beat same-head sum on at least 3 of 4 systems (or is identical). "
                        "Tell the user before doing anything else.**\n")
    return "\n".join(lines)


def e2_report(root: Path) -> str:
    rows = load(sorted(p for p in (Path(root) / "records" / "e2").glob("*.csv") if not p.stem.endswith("_diag")))
    rows = [r for r in rows if not r.get("name")]
    lines = ["# E2: same checkpoint, three composition rules (uniform mean over targets per edit count)", ""]
    by = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by[(r["env"], r["method"], r["stratum"], r["seed"])].append(float(r["rmse"]))
    envs = sorted({r["env"] for r in rows})
    for env in envs:
        lines += [f"## {env}", "", "| method | " + " | ".join(sorted({k[2] for k in by if k[0] == env})) + " |"]
        strata = sorted({k[2] for k in by if k[0] == env})
        lines.append("|---" * (len(strata) + 1) + "|")
        for m in sorted({k[1] for k in by if k[0] == env}):
            cells = []
            for st in strata:
                seeds = [sum(v) / len(v) for k, v in by.items() if k[0] == env and k[1] == m and k[2] == st]
                cells.append(fmt(sum(seeds) / len(seeds)) if seeds else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    failed = [r for r in rows if r["status"] != "ok"]
    lines.append(f"Non-ok cells: {len(failed)}")
    return "\n".join(lines)


def missing_report(root: Path) -> str:
    """Every failed fit and every non-ok cell across all records."""
    root = Path(root)
    lines = ["# Missing or failed comparisons", ""]
    for p in sorted((root / "failures").glob("*.json")) if (root / "failures").exists() else []:
        for m, v in json.loads(p.read_text()).items():
            lines.append(f"- fit failed: {p.stem} {m}: {v['error']}")
    for p in sorted((root / "records").rglob("*.csv")):
        if p.stem.endswith("_diag") or "e6" in p.parts or "e7" in p.parts:
            continue
        with open(p, newline="") as f:
            bad = Counter((r["method"], r["status"]) for r in csv.DictReader(f) if r.get("status") not in ("ok", None))
        for (m, st), c in sorted(bad.items()):
            lines.append(f"- {p.relative_to(root)}: {m} {st} x{c}")
    if len(lines) == 2:
        lines.append("none")
    return "\n".join(lines)
