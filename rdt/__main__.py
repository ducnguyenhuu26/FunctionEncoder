"""Command line: python -m rdt <command> [options]. See RDT_README.md for the full order.

  check                         reference checks of the spec bundle (CPU, seconds)
  setup-external                clone pinned baseline repos into external/ (+ FunctionEncoder 0.1.1)
  fit      --env E --methods M  train (idempotent, resumable)
  tune     --env E --methods M  axis-validation tuning of external baselines
  dev      --env main           three heads on the dev panel
  gate     [--no-freeze]        DEV.csv -> two-stage gate -> freeze.json
  e1 e2 e3 e4 e5 e6 e7 e8 e9 secondary boundary cover    experiments (closed splits need the freeze)
  report                        tables + missing-comparison list
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .config import ROOT, TrainOptions

PINS = {"FEtransfer": ("https://github.com/tyler-ingebrand/FEtransfer", "d1350280ea1a8cde1ba0c2ac22ef2b1b2e50f9c6"),
        "CAMEL": ("https://github.com/MB-29/CAMEL", "44ad224729316d5e85a3e3dd65da01e3189a7321"),
        "TaskExtrapolation": ("https://github.com/yixinw-lab/TaskExtrapolation",
                              "6fe384665fb586bab73a7c04a52237df81d558c8")}


def setup_external():
    ext = ROOT / "external"
    ext.mkdir(exist_ok=True)
    for name, (url, sha) in PINS.items():
        d = ext / name
        if not d.exists():
            subprocess.run(["git", "clone", "--quiet", url, str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "checkout", "--quiet", sha], check=True)
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        assert head == sha, (name, head)
        print(f"{name} @ {head}")
    fe = ext / "fe011"
    if not (fe / "FunctionEncoder").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(fe),
                        "FunctionEncoder==0.1.1"], check=True)
    print("FunctionEncoder 0.1.1 ->", fe)


def run_checks():
    spec = ROOT / "rdt_spec"
    for script in ("protocol.py", "check_math.py", "check_gn.py", "smoke.py"):
        print(f"== {script}", flush=True)
        r = subprocess.run([sys.executable, "-I", str(spec / "checks" / script)], cwd=spec)
        if r.returncode:
            raise SystemExit(f"{script} failed")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rdt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--env", default="main", help="system id(s), comma separated, or main/boundary")
    ap.add_argument("--methods", default=None, help="comma separated method ids")
    ap.add_argument("--split", default="test")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU budget, separate output tree")
    ap.add_argument("--seeds", default=None, help="override seeds, e.g. 41 for a timing run")
    ap.add_argument("--root", default=str(ROOT / "runs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--set", action="append", default=[], help="RunConfig override key=value (timing runs only)")
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--allow-code-change", action="store_true")
    a = ap.parse_args(argv)

    if a.command == "check":
        return run_checks()
    if a.command == "setup-external":
        return setup_external()

    from .experiments import common, control, group_a, rollout, variants
    from . import report

    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = json.loads(v)
    opts = TrainOptions(device=a.device, threads=a.threads or None, checkpoint_every=a.checkpoint_every,
                        log_every=a.log_every)
    ctx = common.Ctx(root=Path(a.root), smoke=a.smoke, seeds=[int(s) for s in a.seeds.split(",")] if a.seeds else None,
                     opts=opts, allow_code_change=a.allow_code_change, overrides=over)
    envs = common.envs_of(a.env)
    methods = a.methods.split(",") if a.methods else None
    cmd = a.command
    if cmd == "gate":
        out = group_a.gate_and_freeze(ctx, do_freeze=not a.no_freeze)
        print(json.dumps(out, indent=1, default=str)[:4000])
        return
    if cmd == "report":
        root = ctx.tag_root
        rep = root / "reports"
        rep.mkdir(parents=True, exist_ok=True)
        for name, fn in (("E1_test.md", lambda: report.e1_report(root)), ("E2.md", lambda: report.e2_report(root)),
                         ("missing.md", lambda: report.missing_report(root))):
            try:
                (rep / name).write_text(fn())
                print("wrote", rep / name)
            except FileNotFoundError as exc:
                print(f"skip {name}: {exc}")
        return
    if cmd == "e5":
        runs = variants.E5_RUNS if a.env == "main" else [r for r in variants.E5_RUNS if r[0] in envs]
        for env, pair in runs:
            print(variants.e5(ctx, env, pair))
        return
    for env in envs:
        if cmd == "fit":
            group_a.fit(ctx, env, methods or ["psd_v2", "lft", "psd_v1"])
        elif cmd == "tune":
            k = ctx.run(ctx.config(env)).env.k
            group_a.tune(ctx, env, methods or ["rte_adapt", f"camel_r{k}", f"camel_r{2 * k}", "maml1", "maml5",
                                               "fe_small"])
        elif cmd == "dev":
            print(group_a.dev(ctx, env))
        elif cmd == "e1":
            print(group_a.e1(ctx, env, a.split, methods))
        elif cmd == "e2":
            print(group_a.e2(ctx, env))
        elif cmd == "e3":
            print(variants.e3(ctx, env))
        elif cmd == "cover":
            out = ctx.tag_root / "records" / "e3" / f"cover_{env}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            for r in variants.cover(env, out):
                print(r)
        elif cmd == "e4":
            print(variants.e4(ctx, env, split=a.split))
        elif cmd == "e6":
            print(rollout.e6(ctx, env, a.split, methods=methods))
        elif cmd == "e7":
            print(control.e7(ctx, env, methods))
        elif cmd == "e8":
            print(group_a.e8(ctx, env, a.split, methods))
        elif cmd == "e9":
            print(group_a.e9(ctx, env, a.split, methods=methods))
        elif cmd in ("secondary", "boundary"):
            print(group_a.secondary(ctx, env, methods))
        else:
            raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
