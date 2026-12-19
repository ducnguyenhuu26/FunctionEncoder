"""Launcher: two queues, Arm7 alone in its own (ACCEPTANCE.md); queues map to GPUs cyclically.

    python -m rdt.launch --stage dev                       # 2 GPUs: one queue per GPU
    python -m rdt.launch --stage dev --gpus 0              # 1 GPU (Colab A100): both queues share it
    python -m rdt.launch --stage "tune,e1,e2" --root /content/drive/MyDrive/rdt/runs

Two processes on one GPU change no result (each run is deterministic on its own); they
only fill the gaps between the small kernels of a single run. Arm7 (40000 steps, width
512) is about as long as the three other systems together, so the two queues balance.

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

QUEUES = [["Quad3D_fixg", "ArmPayload_fixg", "AUV"], ["Arm7"]]


def worker(gpu, envs, stages, extra, logdir, results, lock):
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
            with lock:
                results.append((gpu, stage, env, rc, time.time() - t0))
            print(f"[gpu{gpu}] {stage} {env} rc={rc} {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="comma separated rdt commands, run per system")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--serial", action="store_true", help="one queue with all systems (debugging)")
    ap.add_argument("--extra", default="", help="extra arguments passed to every command")
    a = ap.parse_args(argv)
    gpus = [int(g) for g in a.gpus.split(",")]
    queues = [QUEUES[0] + QUEUES[1]] if a.serial else QUEUES
    extra = (["--smoke"] if a.smoke else []) + ["--root", a.root] + [x for x in a.extra.split() if x]
    root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
    logdir = root / ("smoke" if a.smoke else "main") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stages = [s for s in a.stage.split(",") if s]
    results, lock = [], threading.Lock()
    th = [threading.Thread(target=worker, args=(gpus[i % len(gpus)], envs, stages, extra, logdir, results, lock))
          for i, envs in enumerate(queues)]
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
