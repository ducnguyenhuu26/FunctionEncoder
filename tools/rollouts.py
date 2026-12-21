"""Fill the remaining Roll cells of Table 1 from existing checkpoints. Trains nothing.

    python tools/rollouts.py --drive /content/drive/MyDrive/rdt      # all seven systems, resumable
    python tools/rollouts.py --root $RUNS --envs Quad3D_fixg         # one system

--drive runs one process per system. The extension systems were frozen under their own plan and
manifest (<root>/main/plan.json, main_new.csv); their processes use a temporary copy of the code
with these two files, so the clone stays as it is. Finished systems are skipped on a rerun.

Two gaps of `python -m rdt e6`, closed here without touching rdt/ (its hash is in the freeze):
1. E6 divides each state coordinate by its training SD + 1e-6. The BlueROV2 reference states have
   x = y = z = 0, so any motion counted as divergence. Coordinates that are constant in the
   reference states (SD < 1e-9) are left out of the position mean. No other Table 1 system has one.
2. E6 cannot roll out RTE and CAMEL. Both are one-step predictors, called here as in E1.
Records go to records/e6_extra/<env>_test.csv; the records of `rdt e6` are not modified.
"""
import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdt.experiments import rollout  # noqa: E402
from rdt.experiments.common import Ctx  # noqa: E402
from rdt.methods import obtain, tuning_path  # noqa: E402
from rdt.predictors import CamelPhiPredictor, RtePredictor  # noqa: E402

FIRST = ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7")         # RTE and CAMEL only
EXTRA = ("Panda7", "BlueROV2", "TriFinger")                       # BlueROV2: every row
OLD_SD = "SQ.append(sd.q[:sd.n_base].std(0) + 1e-6)"
NEW_SD = "SQ.append(_position_scale(sd.q[:sd.n_base]))"
OLD_OUT = 'ctx.records("e6", env, split)'
NEW_OUT = 'ctx.records("e6_extra", env, split + ".part")'


def position_scale(q):
    """Training SD per coordinate. Constant ones get an infinite scale (zero contribution) and
    the others are rescaled so that the mean runs over the varying coordinates only."""
    raw = q.std(0)
    keep = raw >= 1e-9
    s = np.where(keep, raw + 1e-6, np.inf)
    return s if keep.all() else s * np.sqrt(keep.mean())


def step_fn(sr, m, tuned):
    if m == "rte_adapt":
        p = RtePredictor(obtain(sr, m, tuned), obtain(sr, "ctx", tuned), sr.train_lams)

        def f(x, xq, u, lam):
            a2 = p.train_lams.to(lam.device)[p.nearest_single(lam)]
            a1 = torch.zeros_like(lam)
            z = p.anchor.parts(x, xq, u)
            return p.model.forward_rel(x, u, p.anchor.apply(z, a1), p.anchor.apply(z, a2), lam, lam - a2)
        return f
    p = CamelPhiPredictor(obtain(sr, m, tuned), sr.train_lams)
    return lambda x, xq, u, lam: p.model.predict_known(x, u, lam, p.transform)


def patched_e6():
    src = Path(rollout.__file__).read_text(encoding="utf-8")
    for old in (OLD_SD, OLD_OUT):
        assert src.count(old) == 1, f"rollout.py changed: {old}"
    src = src.replace(OLD_SD, NEW_SD).replace(OLD_OUT, NEW_OUT)
    ns = dict(rollout.__dict__, _position_scale=position_scale)
    exec(compile(src, rollout.__file__, "exec"), ns)
    base = ns["model_fns"]

    def model_fns(sr, methods, head, tuned, n_orders=24):
        special = [m for m in methods if m == "rte_adapt" or m.startswith("camel_phi")]
        fns = base(sr, [m for m in methods if m not in special], head, tuned, n_orders)
        fns.update({m: [step_fn(sr, m, tuned)] for m in special})
        return fns
    ns["model_fns"] = model_fns

    def no_training(ctx, env, methods, cfg=None):
        sr = ctx.run(cfg or ctx.config(env))
        tuned = ns["load_tuning"](ctx.tag_root, env)
        for m in methods:
            obtain(sr, m, tuned, train=False)          # FileNotFoundError if a checkpoint is missing
        return sr
    ns["fit"] = no_training
    return ns["e6"]


def camel_rank(tag_root, env, k):
    """Rank with the lower single-factor validation error, never chosen on test."""
    p = tuning_path(tag_root, env)
    if not p.exists():
        return k
    sc = json.loads(p.read_text())["scores"]
    val = {r: min(c["score"] for c in sc[f"camel_r{r}"]) for r in (k, 2 * k) if f"camel_r{r}" in sc}
    return min(val, key=val.get) if val else k


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", help="folder with runs/ and table1_cefe16e_v1/runs/")
    ap.add_argument("--jobs", type=int, default=3, help="systems at the same time (with --drive)")
    ap.add_argument("--root")
    ap.add_argument("--envs")
    ap.add_argument("--all-methods", action="store_true", help="every Table 1 row, not only RTE and CAMEL")
    ap.add_argument("--methods", default=None, help="explicit comma separated list (testing)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.drive:
        return run_all(Path(a.drive).resolve(), a.jobs, a.smoke)
    if not (a.root and a.envs):
        ap.error("give --drive, or --root and --envs")
    e6 = patched_e6()
    for env in a.envs.split(","):
        ctx = Ctx(root=Path(a.root).resolve(), smoke=a.smoke, allow_code_change=True)
        head = ctx.selected()
        rank = camel_rank(ctx.tag_root, env, ctx.run(ctx.config(env)).env.k)
        ms = ["rte_adapt", f"camel_phi_r{rank}"]
        if a.all_methods:
            ms = ["add_quad", "ctx", "ctx_spd"] + ms + ["same_sum", "same_chain", head]
        out = e6(ctx, env, methods=a.methods.split(",") if a.methods else ms)
        final = ctx.records("e6_extra", env, "test")
        os.replace(out, final)                              # appears only when complete
        show(env, final)


def show(env, path):
    roll, bad = roll10(path)
    print(f"\n## {env}  10-step rollout, mean +- sd over seeds  invalid rows: {bad or 'none'}")
    for m, (err, div) in roll.items():
        sd = st.stdev(err) if len(err) > 1 else float("nan")
        print(f"{m:22s} {st.mean(err):.4f} +- {sd:.4f} (n={len(err)})  diverged {st.mean(div):.3f}", flush=True)


def code_with_plan(plan_dir: Path, tmp: Path) -> Path:
    """Temporary copy of the code that reads the plan and manifest of the extension run."""
    dst = tmp / "code"
    for d in ("rdt", "rdt_spec", "tools"):
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("plan.json", "main_new.csv"):
        shutil.copyfile(plan_dir / f, dst / "rdt_spec" / "spec" / f)
    try:
        os.symlink(ROOT / "external", dst / "external", target_is_directory=True)
    except OSError:                                         # Windows without symlink rights
        shutil.copytree(ROOT / "external", dst / "external")
    return dst


def run_all(drive: Path, jobs: int, smoke=False):
    tag = "smoke" if smoke else "main"
    ext = drive / "table1_cefe16e_v1"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        todo, files, failed = [], [], []
        ext_code = None
        for env in FIRST + EXTRA:
            extra = env in EXTRA
            root = (ext if extra else drive) / "runs"
            rec = root / tag / "records" / "e6_extra" / f"{env}_test.csv"
            files.append((env, rec))
            if rec.exists():
                print(f"{env}: done before, skipped")
                continue
            if extra and ext_code is None:
                ext_code = code_with_plan(root / tag, Path(tmp))
            code = ext_code if extra else ROOT
            cmd = [sys.executable, str(code / "tools" / "rollouts.py"), "--root", str(root), "--envs", env]
            cmd += ["--all-methods"] * (env == "BlueROV2") + ["--smoke"] * smoke
            cache = ext / "cache" if extra else drive / "rdt_cache"
            todo.append((env, cmd, dict(os.environ, RDT_CACHE=str(cache), PYTHONUNBUFFERED="1"), code, root / tag))
        live, t0 = {}, time.time()
        while todo or live:
            while todo and len(live) < jobs:
                env, cmd, ev, cwd, tr = todo.pop(0)
                log = tr / "logs" / f"rollouts_{env}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                live[env] = (subprocess.Popen(cmd, cwd=cwd, env=ev, stdout=open(log, "w"), stderr=subprocess.STDOUT), log)
                print(f"[{time.time() - t0:5.0f}s] {env}: started", flush=True)
            time.sleep(1)
            for env, (p, log) in list(live.items()):
                if p.poll() is not None:
                    del live[env]
                    print(f"[{time.time() - t0:5.0f}s] {env}: {'ok' if p.returncode == 0 else 'FAILED'}", flush=True)
                    if p.returncode:
                        failed.append(env)
                        print(log.read_text(errors="replace")[-1500:], flush=True)
        for env, rec in files:
            if rec.exists():
                show(env, rec)
        print("\nFAILED: " + ", ".join(failed) if failed else "\nALL 7 SYSTEMS DONE")
        return 1 if failed else 0


def roll10(path, horizon="10"):
    import csv
    acc, bad = {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["horizon"] != horizon:
                continue
            if r["status"] != "ok":
                bad[r["method"]] = bad.get(r["method"], 0) + 1
                continue
            w = float(r["weight"])
            s = acc.setdefault(r["method"], {}).setdefault(r["seed"], [0.0, 0.0, 0.0])
            s[0] += w * float(r["error"])
            s[1] += w * float(r["diverged_frac"])
            s[2] += w
    return {m: ([s[0] / s[2] for s in v.values()], [s[1] / s[2] for s in v.values()]) for m, v in acc.items()}, bad


if __name__ == "__main__":
    sys.exit(main())
