"""ALLOY-Sum and ALLOY-Chain under an imprecise descriptor (the open cells of tab:finer). No training, CPU is enough.

    python tools/noise_rules.py --drive /content/drive/MyDrive/rdt --out /content/drive/MyDrive/alloy_noise

Same checkpoints, test panel and perturbed descriptors as E9. Both rules act on the perturbed descriptor, in which
every coordinate is nonzero, so the chain applies all k factors (at most 24 orders; errors averaged over orders).
--drive is only read. --out gets one E.csv per system; finished systems are skipped. ALLOY itself is evaluated again
and compared with the E9 record, which shows that checkpoint, panel and noise are the same.
"""
import argparse
import copy
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAIN = ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7")
EXTRA = ("BlueROV2", "TriFinger", "Panda7")                    # frozen under their own plan
AMPS = (0.05, 0.1, 0.2)
HEAD = "psd_v2"
NAMES = {f"same_sum:{HEAD}": "ALLOY-Sum", f"same_chain:{HEAD}": "ALLOY-Chain", HEAD: "ALLOY"}


def noisy_rules(sr, pt, rec, amps=AMPS):
    """Add ALLOY, its sum and its chain at every noise level to ``rec``."""
    import torch
    from rdt.evaluate import _add_scores, ckpt_of, rmse_of
    from rdt.experiments.group_a import wrong_descriptor
    from rdt.predictors import rule_predictions
    head = sr.get(HEAD, train=False)
    ck = ckpt_of(head)
    for a in amps:
        noisy = copy.copy(pt)                                  # targets and queries stay, only lam changes
        noisy.lam = wrong_descriptor(pt.lam, sr.cfg.seeds, [p.tasks for p in pt.panels], a)
        r, mode = rule_predictions(head, noisy), f"wrong{a:g}"
        rec.add(sr, "test", HEAD, "primary", pt, r["joint"], mode=mode, ckpt=ck)
        rec.add(sr, "test", f"same_sum:{HEAD}", "primary", pt, r["same_sum"], mode=mode, ckpt=ck)
        errs = torch.stack([torch.stack([rmse_of(z, pt.y[:, t], pt.Q) for z in p]).mean(0)
                            for t, p in enumerate(r["chains"])], 1)
        _add_scores(rec, sr, "test", f"same_chain:{HEAD}", "primary", pt, errs, mode, ck)


def work(a):
    from rdt import data
    from rdt.config import TrainOptions
    from rdt.evaluate import Recorder, panel_tensors
    from rdt.experiments.common import Ctx, write_records
    from rdt.tasks import manifest_tasks
    data._atomic_savez = lambda *x, **k: None                  # the cache on Drive is read, never written
    ctx = Ctx(root=Path(a.root), smoke=a.smoke, allow_code_change=True,
              opts=TrainOptions(device="cpu", threads=a.threads))
    ctx.guard("test")
    sr = ctx.run(ctx.config(a.env))
    rec = Recorder()
    noisy_rules(sr, panel_tensors(sr, "test", manifest_tasks(a.env, "test")), rec)
    write_records(rec, Path(a.out) / f"{a.env}.csv", meta=sr.record())


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compare(new, old_path):
    """Largest relative difference of ALLOY from the E9 record, or None without a record."""
    if not old_path.exists():
        return None
    key = lambda r: (r["seed"], r["task_id"], r["mode"])
    old = {key(r): r for r in read(old_path) if r["method"] == HEAD}
    mine = [r for r in new if r["method"] == HEAD]
    if len(mine) != len(old) or any(key(r) not in old for r in mine):
        return float("inf")
    if any(r["panel_hash"] != old[key(r)]["panel_hash"] or r["ckpt_hash"] != old[key(r)]["ckpt_hash"] for r in mine):
        return float("inf")
    return max(abs(float(r["rmse"]) / float(old[key(r)]["rmse"]) - 1) for r in mine)


def weighted(rows, method, mode):
    """Mean over seeds of the weighted task error of one system."""
    by = {}
    for r in rows:
        if r["method"] == method and r["mode"] == mode:
            if r["status"] != "ok":
                return float("nan")
            w = float(r["weight"])
            s = by.setdefault(r["seed"], [0.0, 0.0])
            s[0] += w * float(r["rmse"])
            s[1] += w
    return sum(x / w for x, w in by.values()) / len(by)


def main(a):
    tag = "smoke" if a.smoke else "main"
    drive, out = Path(a.drive).resolve(), Path(a.out).resolve()
    if not (drive / "runs" / tag / "freeze.json").exists():
        sys.exit(f"cannot see the runs in {drive}: share the folder with this account and add a shortcut to My Drive")
    out.mkdir(parents=True, exist_ok=True)
    ext = drive / "table1_cefe16e_v1"
    table, bad = {}, []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        code_ext = Path(tmp) / "code"                          # the extension systems read their own plan
        for d in ("rdt", "rdt_spec", "tools"):
            shutil.copytree(ROOT / d, code_ext / d, ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("plan.json", "main_new.csv"):
            shutil.copyfile(ext / "runs" / tag / f, code_ext / "rdt_spec" / "spec" / f)
        for env in a.envs.split(","):
            base, code, cache = (ext, code_ext, ext / "cache") if env in EXTRA else (drive, ROOT, drive / "rdt_cache")
            path, t0 = out / f"{env}.csv", time.time()
            if not path.exists():
                print(f"{env} ...", flush=True)
                cmd = [sys.executable, str(code / "tools" / "noise_rules.py"), "--env", env, "--root",
                       str(base / "runs"), "--out", str(out), "--threads", str(a.threads), *["--smoke"] * a.smoke]
                if subprocess.run(cmd, cwd=code, env=dict(os.environ, RDT_CACHE=str(cache))).returncode:
                    bad.append(env)
                    continue
            rows = read(path)
            diff = compare(rows, base / "runs" / tag / "records" / "e9" / f"{env}_test.csv")
            ok = diff is not None and diff < 0.01
            if not ok:
                bad.append(f"{env} (ALLOY differs from E9: {diff})")
            table[env] = {m: [weighted(rows, m, f"wrong{x:g}") for x in AMPS] for m in NAMES}
            print(f"{env} done in {time.time() - t0:.0f}s, ALLOY vs E9: {'same' if ok else 'DIFFERENT'} ({diff})",
                  flush=True)
    print(f"\n{'':<29}" + "".join(f"a={x:<8g}" for x in AMPS))
    for env, t in table.items():
        for m, v in t.items():
            print(f"{env:<17}{NAMES[m]:<12}" + "".join(f"{x:<10.4f}" for x in v))
    if len(table) == len(MAIN + EXTRA):
        for m in NAMES:
            means = [sum(t[m][i] for t in table.values()) / len(table) for i in range(len(AMPS))]
            print(f"{'MEAN of 7':<17}{NAMES[m]:<12}" + "".join(f"{x:<10.4f}" for x in means))
    print("\nFAILED: " + ", ".join(bad) if bad else f"\nALL DONE, records in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drive")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    p.add_argument("--envs", default=",".join(MAIN + EXTRA))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--env", help=argparse.SUPPRESS)
    p.add_argument("--root", help=argparse.SUPPRESS)
    args = p.parse_args()
    sys.exit(work(args) if args.env else main(args))
