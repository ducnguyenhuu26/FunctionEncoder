"""Table 1 cells from the raw E1/E6 records. Usage: python tools/table1_cells.py $RUNS/main

All/Tail/Extr. come from records/e1 via rdt.stats, Roll. from records/e6 at 10 steps (task weights
renormalised over the rollout tasks). CAMEL's rank is picked on axis validation (tuning/<env>.json),
never on test. Prints mean +- sample sd over seeds, the rollout divergence rate.
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdt.report import load  # noqa: E402
from rdt.stats import summarize  # noqa: E402

ENVS = {"Quad3D_fixg": 4, "ArmPayload_fixg": 4, "AUV": 5, "Arm7": 5}


def ms(vals):
    v = list(vals)
    return f"{st.mean(v):.4f}+-{st.stdev(v):.4f} (n={len(v)})" if len(v) > 1 else "--"


def rollouts(path, horizon=10):
    num, den, div, bad = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(int)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["horizon"]) != horizon:
                continue
            key = (r["method"], int(r["seed"]))
            if r["status"] != "ok":
                bad[r["method"]] += 1
                continue
            w = float(r["weight"])
            num[key] += w * float(r["error"])
            div[key] += w * float(r["diverged_frac"])
            den[key] += w
    out = defaultdict(lambda: ([], []))
    for (m, s) in sorted(num):
        out[m][0].append(num[m, s] / den[m, s])
        out[m][1].append(div[m, s] / den[m, s])
    return out, dict(bad)


root = Path(sys.argv[1])
head = json.loads((root / "freeze.json").read_text())["selected"]
print("frozen head:", head)
for env, k in ENVS.items():
    rows = load([root / "records" / "e1" / f"{env}_test.csv"])
    roll, bad = rollouts(root / "records" / "e6" / f"{env}_test.csv")
    sc = json.loads((root / "tuning" / f"{env}.json").read_text())["scores"]
    val = {r: min(c["score"] for c in sc[f"camel_r{r}"]) for r in (k, 2 * k)}
    rank = min(val, key=val.get)
    print(f"\n## {env}   CAMEL rank {rank} (axis validation {val})   invalid rollout rows: {bad or 'none'}")
    names = [("Additive", "add_quad"), ("cMLP", "ctx"), ("DeLaN-c", "ctx_spd"), ("RTE", "rte_adapt"),
             ("CAMEL", f"camel_phi_r{rank}"), ("ALLOY-Sum", f"same_sum:{head}"),
             ("ALLOY-Chain", f"same_chain:{head}"), ("ALLOY", head)]
    for label, m in names:
        s = summarize(rows, env, m)
        r = f"{ms(roll[m][0])} div {st.mean(roll[m][1]):.3f}" if m in roll else "--"
        print(f"{label:12s} All {ms(s['seeds'].values())} | Tail {ms(s['tail10'].values())} | "
              f"Extr {ms(s['strata']['extra']['by_seed'].values())} | Roll {r}")
