"""Two-GPU launcher: one worker per GPU, Arm7 alone on its own device (ACCEPTANCE.md).

    python -m rdt.launch --stage dev            # fit three heads + dev panel, 4 systems
    python -m rdt.launch --stage e1             # after `python -m rdt gate`
    python -m rdt.launch --stage "tune,e1,e2,e8,e9,secondary"

Each queue runs its commands sequentially in fresh processes (host baselines need a
process without this repository's FunctionEncoder 0.2.0 imported). Logs go to
runs/<tag>/logs/. A failing command is logged and the queue continues; the failure stays
visible in failures/ and missing.md.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .config import ROOT

QUEUES = {0: ["Quad3D_fixg", "ArmPayload_fixg", "AUV"], 1: ["Arm7"]}


def worker(gpu, envs, stages, extra, logdir, results):
    env_vars = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for stage in stages:
        for env in envs:
            cmd = [sys.executable, "-m", "rdt", stage, "--env", env] + extra
            log = logdir / f"{stage}_{env}.log"
            t0 = time.time()
            with open(log, "a") as f:
                f.write(f"$ {' '.join(cmd)}\n")
                f.flush()
                rc = subprocess.run(cmd, cwd=ROOT, env=env_vars, stdout=f, stderr=subprocess.STDOUT).returncode
            results.append((gpu, stage, env, rc, time.time() - t0))
            print(f"[gpu{gpu}] {stage} {env} rc={rc} {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="comma separated rdt commands, run per system")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extra", default="", help="extra arguments passed to every command")
    a = ap.parse_args(argv)
    gpus = [int(g) for g in a.gpus.split(",")]
    queues = QUEUES if len(gpus) == 2 else {gpus[0]: QUEUES[0] + QUEUES[1]}
    if len(gpus) == 2:
        queues = {gpus[0]: QUEUES[0], gpus[1]: QUEUES[1]}
    extra = (["--smoke"] if a.smoke else []) + [x for x in a.extra.split() if x]
    logdir = ROOT / "runs" / ("smoke" if a.smoke else "main") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stages = [s for s in a.stage.split(",") if s]
    results = []
    th = [threading.Thread(target=worker, args=(g, envs, stages, extra, logdir, results)) for g, envs in queues.items()]
    for t in th:
        t.start()
    for t in th:
        t.join()
    bad = [r for r in results if r[3] != 0]
    print(f"done: {len(results)} commands, {len(bad)} failed")
    for r in bad:
        print("  FAILED", r)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
