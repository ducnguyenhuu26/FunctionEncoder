"""Last experiments of the paper in one command. Resumable; finished parts are skipped.

    python tools/final.py --drive /content/drive/MyDrive/rdt --mps

Records go to <root>/main/records/final/, per system E:
    axis_E.csv, select_E.json   cMLP (ctx) and DeLaN-c (ctx_spd) at 0.3x, 1x and 3x their learning rate, scored
                                on single changes at unseen levels only; the rate is chosen here
    test_E.csv                  test panel: every rate (@lr=...), the same two baselines with the extra inputs
                                1/(1+lam)-1 and log(1+lam) at the chosen rate (ctx_feat, ctx_spd_feat), and the
                                chain that averages predictions over orders (chain_mean) next to the reported
                                chain (same_chain), which averages errors
    e2_E.csv                    the two chains by number of changed factors
    N48000_E.csv                three times the labels, on the four systems of the data ablation
E8 (records/e8) is run for the four main systems where its record is missing or has a method that failed.
Finished fits are loaded, so only the failed ones cost time; the old record is copied to logs/final first.

Lives outside rdt/ because the freeze stores the hash of rdt/. The choice never sees a combination, and
tuning/E.json is left alone, so no reported number changes.
"""
import argparse
import csv
import dataclasses
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

MAIN = ("Arm7", "AUV", "Quad3D_fixg", "ArmPayload_fixg")
EXTRA = ("Panda7", "BlueROV2", "TriFinger")                    # frozen under their own plan
DATA = ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Panda7")     # systems of the N = 1000, 4000 ablation
BASE = ("ctx", "ctx_spd")
FACTORS = (0.3, 1.0, 3.0)
HEAD = "psd_v2"


# ---------------------------------------------------------------- work of one process

def register_features():
    """cMLP and DeLaN-c that also see 1/(1+lam)-1 and log(1+lam), at the matched parameter count."""
    import torch
    from rdt import evaluate, methods, pipeline
    from rdt.models import reference_params
    from rdt.models.baselines import CtxAffine, CtxSpd
    from rdt.models.common import match_width, n_params

    def more(cls, name):
        class Feat(cls):
            method = name

            def __init__(self, dims, seeds, *a):
                super().__init__(dataclasses.replace(dims, k=3 * dims.k), seeds, *a)

            def apply(self, p, lam):
                return super().apply(p, torch.cat([lam, 1 / (1 + lam) - 1, torch.log1p(lam)], -1))
        return Feat

    new = {"ctx_feat": (more(CtxAffine, "ctx_feat"), False), "ctx_spd_feat": (more(CtxSpd, "ctx_spd_feat"), True)}
    build = pipeline.build

    def build_more(method, dims, seeds, cfg, **kw):
        if method not in new:
            return build(method, dims, seeds, cfg, **kw)
        cls, matrix = new[method]
        tail = (cfg.width_A,) if matrix else ()
        w = match_width(lambda x: n_params(cls(dims, (0,), x, *tail)), reference_params(dims, cfg.width, cfg.width_A))
        return cls(dims, seeds, w, *tail)

    pipeline.build = build_more
    methods.LOCAL = methods.LOCAL + tuple(new)
    evaluate.DESCRIPTOR_MODELS = evaluate.DESCRIPTOR_MODELS + tuple(new)


def rate(method, factor):
    """Tuning entry. Factor 1 gives {} and so reuses the checkpoint of Table 1."""
    return {} if factor == 1.0 else {method: dict(lr=2e-3 * factor)}


def chains(sr, split, pt, rec):
    import torch
    from rdt.evaluate import _add_scores, ckpt_of, rmse_of
    from rdt.predictors import rule_predictions
    head = sr.get(HEAD, train=False)
    per_target = [torch.stack(p) for p in rule_predictions(head, pt)["chains"]]           # T x [O,E,Q,d]
    rec.add(sr, split, f"chain_mean:{HEAD}", "primary", pt, torch.stack([p.mean(0) for p in per_target], 1),
            ckpt=ckpt_of(head))
    errs = torch.stack([torch.stack([rmse_of(z, pt.y[:, t], pt.Q) for z in p]).mean(0)
                        for t, p in enumerate(per_target)], 1)
    _add_scores(rec, sr, split, f"same_chain:{HEAD}", "primary", pt, errs, "zero", ckpt_of(head))


def work(a):
    from rdt.config import TrainOptions
    from rdt.evaluate import Recorder, evaluate_zero, panel_tensors
    from rdt.experiments.common import Ctx, write_records
    from rdt.methods import obtain
    from rdt.tasks import axis_tasks, e2_tasks, manifest_tasks
    register_features()
    ctx = Ctx(root=Path(a.root), smoke=a.smoke, allow_code_change=True, opts=TrainOptions(threads=a.threads))
    ctx.guard("test")
    assert a.smoke or ctx.selected() == HEAD                   # a smoke gate may pick another head
    env, out = a.env, lambda name: ctx.records("final", f"{name}_{a.env}")
    if a.work == "big":
        n = 480 if a.smoke else 48000
        sr = ctx.run(ctx.config(env, tag="abl", N=n))
        ms = [HEAD, "lft", *BASE]
        for m in ms:
            obtain(sr, m, train=True)
        rec = Recorder()
        evaluate_zero(sr, "test", panel_tensors(sr, "test", manifest_tasks(env, "test")), ms, rec, diagnostics=False)
        for r in rec.rows:
            r["method"] += f"@N={n}"
        return write_records(rec, out(f"N{n}"), meta=sr.record())
    sr = ctx.run(ctx.config(env))
    if a.work == "fit":
        return obtain(sr, a.method, rate(a.method, a.factor), train=True)

    def every_rate(split, pt):
        rec = Recorder()
        for f in FACTORS:
            for m in BASE:
                sub = Recorder()
                evaluate_zero(sr, split, pt, [m], sub, tuned=rate(m, f), diagnostics=False)
                for r in sub.rows:
                    r["method"] = f"{m}@lr={f:g}"
                rec.rows += sub.rows
        return rec

    if a.work == "select":
        rec = every_rate("axis", panel_tensors(sr, "axis", axis_tasks(env, sr.env.k)))
        score = {m: {f: st.mean(float(r["rmse"]) for r in rec.rows if r["method"] == f"{m}@lr={f:g}") for f in FACTORS}
                 for m in BASE}
        score = {m: {f: s if s == s else float("inf") for f, s in v.items()} for m, v in score.items()}  # failed fit
        assert all(min(v.values()) < float("inf") for v in score.values()), score
        write_records(rec, out("axis"))
        out("select").with_suffix(".json").write_text(
            json.dumps(dict(score=score, chosen={m: min(v, key=v.get) for m, v in score.items()}), indent=1))
        return
    chosen = json.loads(out("select").with_suffix(".json").read_text())["chosen"]
    if a.work == "feat":
        lr = rate(a.method, chosen[a.method]).get(a.method, {})
        return obtain(sr, a.method + "_feat", {a.method + "_feat": lr}, train=True)
    assert a.work == "test"
    pt = panel_tensors(sr, "e2", e2_tasks(env, sr.env.k))
    rec = Recorder()
    chains(sr, "e2", pt, rec)
    write_records(rec, out("e2"))
    pt = panel_tensors(sr, "test", manifest_tasks(env, "test"))
    rec = every_rate("test", pt)
    for m in BASE:
        evaluate_zero(sr, "test", pt, [m + "_feat"], rec, diagnostics=False,
                      tuned={m + "_feat": rate(m, chosen[m]).get(m, {})})
    chains(sr, "test", pt, rec)
    write_records(rec, out("test"), meta=dict(sr.record(), chosen=chosen))      # last: marks the system as done


# ---------------------------------------------------------------- launcher

def e8_methods(tag_root, env):
    k = 5 if env in ("Arm7", "AUV") else 4
    small = json.loads((tag_root / "tuning" / f"{env}.json").read_text())["chosen"]["fe_small"]["n_basis"]
    return (f"psd_v2,psd_v1,lft,add_quad,ctx,ctx_spd,camel_r{k},camel_r{2 * k},fe_b100,fe_b{small},"
            "maml1,maml5,transformer,cadm,tmcl,split_search,span")


def failed_methods(path):
    """Methods with a row that is not ok; None if there is no record."""
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return sorted({r["method"] for r in csv.DictReader(f) if r["status"] != "ok"})


def launch(a):
    from rollouts import code_with_plan
    from table1 import Job, schedule, start_mps, stop_mps
    drive, tag = Path(a.drive).resolve(), "smoke" if a.smoke else "main"
    ext = drive / "table1_cefe16e_v1"
    smoke = ["--smoke"] * a.smoke
    logs = drive / "runs" / tag / "logs" / "final"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ext_code = code_with_plan(ext / "runs" / tag, Path(tmp))
        jobs = []
        for env in MAIN + EXTRA:
            base, code, cache = (ext, ext_code, ext / "cache") if env in EXTRA else (drive, ROOT, drive / "rdt_cache")
            root, slow = base / "runs", 5.0 if env == "Arm7" else 1.0
            records = root / tag / "records"

            def add(name, args, deps=(), cost=1.0, cache=cache):
                cmd = [sys.executable, str(code / "tools" / "final.py"), "--env", env, "--root", str(root),
                       "--cache", str(cache), *args, *smoke]
                jobs.append(Job(name, [cmd], deps, cost))
                return name

            if not (records / "final" / f"test_{env}.csv").exists():
                fits = [add(f"fit_{env}_{m}_{f:g}", ["--work", "fit", "--method", m, "--factor", str(f)], cost=slow)
                        for m in BASE for f in FACTORS if f != 1.0]
                sel = add(f"select_{env}", ["--work", "select"], fits, 0.1)
                feat = [add(f"feat_{env}_{m}", ["--work", "feat", "--method", m], [sel], slow) for m in BASE]
                add(f"test_{env}", ["--work", "test"], feat, 0.2)
            if env in DATA and not (records / "final" / f"N{480 if a.smoke else 48000}_{env}.csv").exists():
                # large training set: cached on the local disk, not on Drive
                add(f"big_{env}", ["--work", "big"], cost=6.0, cache=Path(tempfile.gettempdir()) / "rdt_big")
            e8_record = records / "e8" / f"{env}_test.csv"
            if env in MAIN and not a.no_e8 and failed_methods(e8_record) != []:
                if e8_record.exists():
                    print(f"E8 {env}: again for {', '.join(failed_methods(e8_record))}", flush=True)
                    logs.mkdir(parents=True, exist_ok=True)
                    kept = logs / f"e8_{env}_with_failures.csv"
                    if not kept.exists():
                        shutil.copyfile(e8_record, kept)
                cmd = [sys.executable, "-m", "rdt", "e8", "--env", env, "--root", str(root), "--allow-code-change",
                       "--methods", e8_methods(root / tag, env), *smoke]
                jobs.append(Job(f"e8_{env}", [cmd], cost=4.0 * slow))
        logs.mkdir(parents=True, exist_ok=True)
        ev = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  RDT_CACHE=str(drive / "rdt_cache"))                                    # E8 only; others use --cache
        bad = []
        if jobs:
            print(f"{len(jobs)} jobs, {a.jobs} at a time, logs in {logs}", flush=True)
            mps = a.mps and start_mps(ev)
            try:
                bad = schedule(jobs, a.jobs, logs, ev, a.every)
            finally:
                if mps:
                    stop_mps()
        for j in bad:
            print(f"\n--- {j.name}\n" + Path(j.log).read_text(errors="replace")[-1500:])
    summary([drive / "runs" / tag, ext / "runs" / tag])
    bad = [j.name for j in bad]
    if not a.no_e8:                                            # a failed fit does not stop the E8 process
        for env in MAIN:
            miss = failed_methods(drive / "runs" / tag / "records" / "e8" / f"{env}_test.csv")
            bad += [f"e8_{env}:{m}" for m in miss or ()]
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL DONE, SAFE TO DISCONNECT")
    return 1 if bad else 0


def summary(roots):
    """Weighted nRMSE (test) per method and system, mean over seeds."""
    cell, bad = {}, 0
    for root in roots:
        for p in sorted((root / "records" / "final").glob("*.csv")):
            if p.name.endswith("_diag.csv") or p.name.startswith(("axis", "e2")):
                continue
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    if r["status"] != "ok":
                        bad += 1
                        continue
                    s = cell.setdefault(r["method"], {}).setdefault(r["env"], {}).setdefault(r["seed"], [0.0, 0.0])
                    s[0] += float(r["weight"]) * float(r["rmse"])
                    s[1] += float(r["weight"])
    envs = [e for e in ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7") + EXTRA]
    print(f"\n{'weighted nRMSE':22s}" + "".join(f"{e[:10]:>11s}" for e in envs) + f"   rows not ok: {bad}")
    for m, v in cell.items():
        print(f"{m:22s}" + "".join(f"{st.mean(x / y for x, y in v[e].values()):11.4f}" if e in v else f"{'--':>11s}"
                                   for e in envs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", help="folder with runs/ and table1_cefe16e_v1/runs/")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--mps", action="store_true")
    ap.add_argument("--no-e8", action="store_true", help="E8 is running elsewhere")
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--work", choices=("fit", "select", "feat", "test", "big"), help="internal: one process")
    for x in ("--env", "--root", "--cache", "--method"):
        ap.add_argument(x)
    ap.add_argument("--factor", type=float)
    a = ap.parse_args(argv)
    if a.drive:
        return launch(a)
    if not (a.work and a.env and a.root and a.cache):
        ap.error("give --drive")
    os.environ["RDT_CACHE"] = a.cache                          # read when rdt.data is imported
    work(a)


if __name__ == "__main__":
    sys.exit(main())
