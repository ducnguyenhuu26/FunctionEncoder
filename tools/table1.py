"""Table 1 in one command, as parallel as one GPU allows, with a live progress board.

    python tools/table1.py --root $RUNS                 # 4 main systems, 8 workers
    python tools/table1.py --root $RUNS --workers 12 --mps

Lives outside rdt/ on purpose: the freeze records the hash of rdt/*.py only, so this file
changes no result and does not invalidate the freeze. Every job is a plain
`python -m rdt <command>` in its own process; each run is deterministic on its own, so the
numbers equal those of the sequential launcher.

Plan per system E (a dependency graph, longest systems first):
    tune_E                      axis tuning (one process: it rewrites tuning/E.json)
    fit_E_<m>                   one process per Table 1 method (needs tune_E)
    eval_E = e1, e2, e6         in sequence (e6 adds Additive to its default set) in one process (they share panel caches)
then `rdt report`. dev and gate run first only when their outputs are missing.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ENVS = ["Arm7", "Quad3D_fixg", "ArmPayload_fixg", "AUV"]       # Arm7 first: about half the work
HEADS = ("psd_v2", "psd_v1", "lft")                             # trained by `dev`
STEP = re.compile(r"(\S+) step (\d+)/(\d+)")


class Job:
    def __init__(self, name, cmds, deps=(), cost=1.0):
        self.name, self.cmds, self.deps, self.cost = name, cmds, set(deps), cost
        self.state, self.rc, self.t0, self.t1, self.log = "wait", None, None, None, None

    def progress(self):
        """Last 'method step t/T' line of the log, as text and fraction."""
        try:
            with open(self.log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except OSError:
            return "starting", None
        hits = STEP.findall(tail)
        if not hits:
            last = [ln for ln in tail.splitlines() if ln.strip() and not ln.startswith("$ ")]
            return (last[-1][:60] if last else "starting"), None
        m, t, n = hits[-1]
        return f"{m} {t}/{n}", int(t) / int(n)


def table1_methods(env):
    from rdt.envs import make_env
    from rdt.experiments.common import group_a_methods
    return group_a_methods(make_env(env).k)


def build_jobs(envs, base, fit_extra, head):
    from rdt.envs import make_env
    jobs = []
    for e in envs:
        w = 2.5 if e == "Arm7" else 1.0
        k = make_env(e).k     # Table 1 only needs RTE and CAMEL tuned (no MAML/FE: Group B)
        tm = f"rte_adapt,camel_r{k},camel_r{2 * k}"
        jobs.append(Job(f"tune_{e}", [["tune", "--env", e, "--methods", tm] + fit_extra], cost=3 * w))
        fits = []
        for m in table1_methods(e):
            if m in HEADS or m == "ctx":
                continue                                   # heads come from dev; ctx runs inside rte_adapt
            ms = "ctx,rte_adapt" if m == "rte_adapt" else m
            j = Job(f"fit_{e}_{m}", [["fit", "--env", e, "--methods", ms] + fit_extra], [f"tune_{e}"],
                    cost=(2 if m == "rte_adapt" else 1) * w)
            jobs.append(j)
            fits.append(j.name)
        roll = f"{head},same_sum,same_chain,ctx,ctx_spd,add_quad"   # E6 set (BENCHMARK.md) + Additive
        jobs.append(Job(f"eval_{e}", [["e1", "--env", e], ["e2", "--env", e], ["e6", "--env", e, "--methods", roll]], fits,
                        cost=0.5 * w))
    for j in jobs:
        j.cmds = [[sys.executable, "-m", "rdt", *c, *base] for c in j.cmds]
    return jobs


def run_job(job, logdir, env_vars):
    job.log = logdir / f"t1_{job.name}.log"
    job.state, job.t0 = "run", time.time()
    rc = 0
    with open(job.log, "a") as f:
        for cmd in job.cmds:
            f.write(f"$ {' '.join(cmd)}\n")
            f.flush()
            r = subprocess.run(cmd, cwd=ROOT, env=env_vars, stdout=f, stderr=subprocess.STDOUT).returncode
            rc = rc or r                                   # keep going: later commands still record cells
    job.rc, job.t1 = rc, time.time()
    job.state = "ok" if rc == 0 else "FAILED"


def gpu_line():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        u, used, tot = [x.strip() for x in out.splitlines()[0].split(",")]
        return f"GPU {u}% | mem {int(used) / 1024:.1f}/{int(tot) / 1024:.0f} GB"
    except Exception:  # noqa: BLE001
        return "GPU n/a"


def fmt(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def board(jobs, t_start):
    n = len(jobs)
    done = [j for j in jobs if j.state in ("ok", "FAILED")]
    run = [j for j in jobs if j.state == "run"]
    frac = sum(j.cost for j in done) + sum(j.cost * (j.progress()[1] or 0) for j in run)
    total = sum(j.cost for j in jobs)
    p = frac / total
    bar = "#" * int(30 * p) + "-" * (30 - int(30 * p))
    el = time.time() - t_start
    eta = f" | ETA ~{fmt(el * (1 - p) / p)}" if p > 0.03 else ""
    lines = [f"\n[{time.strftime('%H:%M:%S')}] [{bar}] {100 * p:5.1f}% | jobs {len(done)}/{n} done, "
             f"{len(run)} running | elapsed {fmt(el)}{eta} | {gpu_line()}"]
    for j in sorted(run, key=lambda j: j.t0):
        txt, fr = j.progress()
        pct = f"{100 * fr:5.1f}%" if fr is not None else "   ..."
        lines.append(f"   {j.name:<34} {pct}  {txt:<28} {fmt(time.time() - j.t0)}")
    bad = [j.name for j in done if j.state == "FAILED"]
    if bad:
        lines.append(f"   FAILED so far (kept, see logs): {', '.join(bad)}")
    print("\n".join(lines), flush=True)


def schedule(jobs, workers, logdir, env_vars, every):
    by = {j.name: j for j in jobs}
    t_start, last = time.time(), 0.0
    threads = []
    while True:
        running = sum(j.state == "run" for j in jobs)
        ready = [j for j in jobs if j.state == "wait" and all(by[d].state in ("ok", "FAILED") for d in j.deps)]
        ready.sort(key=lambda j: -j.cost)
        for j in ready[:max(0, workers - running)]:
            j.state = "run"
            t = threading.Thread(target=run_job, args=(j, logdir, env_vars), daemon=True)
            t.start()
            threads.append(t)
            print(f"[{time.strftime('%H:%M:%S')}] start {j.name}", flush=True)
        for j in jobs:
            if j.state in ("ok", "FAILED") and not getattr(j, "_said", False):
                j._said = True
                print(f"[{time.strftime('%H:%M:%S')}] {j.state:<6} {j.name} ({fmt(j.t1 - j.t0)})", flush=True)
        if all(j.state in ("ok", "FAILED") for j in jobs):
            break
        if time.time() - last >= every:
            board(jobs, t_start)
            last = time.time()
        time.sleep(2)
    board(jobs, t_start)
    return [j for j in jobs if j.state == "FAILED"]


def start_mps(env_vars):
    """CUDA MPS lets the processes share the GPU without time slicing. Off on any doubt."""
    try:
        subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True, capture_output=True, timeout=30)
        ok = subprocess.run([sys.executable, "-c", "import torch; torch.zeros(1).cuda(); print('ok')"],
                            env=env_vars, capture_output=True, text=True, timeout=120).stdout.strip() == "ok"
        if ok:
            print("MPS on", flush=True)
            return True
        stop_mps()
    except Exception as exc:  # noqa: BLE001
        print(f"MPS unavailable ({exc!r}); running without it", flush=True)
    return False


def stop_mps():
    subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, capture_output=True, timeout=30)


def run_now(args, logdir, env_vars, name):
    cmd = [sys.executable, "-m", "rdt", *args]
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(args[:3])}", flush=True)
    with open(logdir / f"t1_{name}.log", "a") as f:
        return subprocess.run(cmd, cwd=ROOT, env=env_vars, stdout=f, stderr=subprocess.STDOUT).returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs", default=",".join(ENVS))
    ap.add_argument("--mps", action="store_true", help="start CUDA MPS (falls back if it fails)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per training process")
    ap.add_argument("--every", type=int, default=30, help="seconds between progress boards")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    envs = [e for e in a.envs.split(",") if e]
    root = Path(a.root).resolve()
    tag = root / ("smoke" if a.smoke else "main")
    logdir = tag / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    base = ["--root", str(root)] + (["--smoke"] if a.smoke else [])
    fit_extra = ["--threads", str(a.threads)]
    nt = str(a.threads)                                   # BLAS/OpenMP threads per process: no oversubscription
    env_vars = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt,
                    MKL_NUM_THREADS=nt)
    mps = a.mps and start_mps(env_vars)
    try:
        missing = [e for e in envs if not (tag / "records" / "dev" / f"{e}.csv").exists()]
        if missing:
            dev = [Job(f"dev_{e}", [["dev", "--env", e] + fit_extra]) for e in missing]
            for j in dev:
                j.cmds = [[sys.executable, "-m", "rdt", *c, *base] for c in j.cmds]
            schedule(dev, a.workers, logdir, env_vars, a.every)
        if (tag / "freeze.json").exists():
            print("freeze.json present: gate already done", flush=True)
        elif run_now(["gate", *base], logdir, env_vars, "gate"):
            raise SystemExit(f"gate failed, see {logdir / 't1_gate.log'}")
        import json
        head = json.loads((tag / "freeze.json").read_text())["selected"]
        print(f"frozen head: {head}", flush=True)
        jobs = build_jobs(envs, base, fit_extra, head)
        print(f"{len(jobs)} jobs, {a.workers} workers, logs in {logdir}", flush=True)
        bad = schedule(jobs, a.workers, logdir, env_vars, a.every)
        run_now(["report", *base], logdir, env_vars, "report")
        rep = tag / "reports" / "E1_test.md"
        if rep.exists():
            print(rep.read_text()[:6000])
        print(f"done; {len(bad)} failed job(s): {[j.name for j in bad]}" if bad else "done; no failures")
        return 1 if bad else 0
    finally:
        if mps:
            stop_mps()


if __name__ == "__main__":
    raise SystemExit(main())
