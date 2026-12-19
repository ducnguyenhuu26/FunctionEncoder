"""CPU/GPU parity with a saved checkpoint and a resume (ACCEPTANCE.md, compute and sequencing:
"Run one small CPU and GPU parity case including a saved checkpoint and resumption before
using full budgets").

    python -m rdt.parity            # needs CUDA; about one minute

Trains psd_v2 and lft (two seeds, small budget) three times: on CPU, on the GPU in one go,
and on the GPU interrupted after a checkpoint and resumed. Compares weights, the training
trace and zero-shot predictions on the dev panel queries. GPU vs GPU-resumed must agree to
float tolerance; CPU vs GPU differs only by GEMM rounding (BENCHMARK: tolerances for
different batched GEMMs). Writes parity.json next to the runs. Exit code 1 on failure.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import models as M
from . import train as tr
from .config import RunConfig, TrainOptions
from .pipeline import SystemRun

TOL_RESUME = 1e-5   # same device, same kernels: only atomic-free reductions may differ
TOL_DEVICE = 2e-3   # relative prediction difference CPU vs GPU after training


class _Stop(Exception):
    pass


def _train(cfg, root, device, method, crash_at=None):
    opts = TrainOptions(device=device, threads=4, checkpoint_every=10 if crash_at else 0, log_every=10)
    sr = SystemRun(cfg, root=root, opts=opts, log=lambda *a, **k: None)
    rd = sr.run_dir(method)
    if crash_at is not None:
        def stop(b, t):
            if t == crash_at:
                raise _Stop
        m = M.build(method, sr.dims, cfg.seeds, cfg).to(sr.device)
        try:
            tr.fit(m, sr.arrays(), cfg, rd, opts, prepare=stop, log=lambda *a: None)
        except _Stop:
            pass
        assert (rd / "checkpoint.pt").exists(), "no checkpoint before the interruption"
    m = M.build(method, sr.dims, cfg.seeds, cfg).to(sr.device)
    rec = tr.fit(m, sr.arrays(), cfg, rd, opts, log=lambda *a: None)
    a = sr.arrays()
    with torch.no_grad():
        p = m.parts(a.x[:, :512], a.xq[:, :512], a.u[:, :512])
        pred = m.apply(p, a.lam[:, :512])
    w = {k: v.detach().cpu().double() for k, v in m.state_dict().items()}
    return w, pred.cpu().double(), [t["loss"] for t in rec["trace"]]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Quad3D_fixg")
    ap.add_argument("--methods", default="psd_v2,lft")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("parity needs a CUDA device")
    cfg = RunConfig.smoke(a.env, seeds=(41, 42), N=256, width=64, steps=40, batch=128, tag="parity")
    tmp = Path(tempfile.mkdtemp(prefix="rdt_parity_"))
    rows, ok = [], True
    try:
        for method in a.methods.split(","):
            wc, pc, lc = _train(cfg, tmp / "cpu", "cpu", method)
            wg, pg, lg = _train(cfg, tmp / "gpu", "cuda", method)
            wr, pr, lr_ = _train(cfg, tmp / "gpu_resume", "cuda", method, crash_at=25)
            r = dict(method=method,
                     resume_weights=max(_rel(wr[k], wg[k]) for k in wg),
                     resume_pred=_rel(pr, pg),
                     resume_trace_equal=bool(np.allclose(lr_, lg, rtol=TOL_RESUME, atol=0)),
                     device_pred=_rel(pg, pc),
                     device_final_loss=[float(x) for x in np.array(lg[-1]) / np.array(lc[-1])])
            r["pass"] = (r["resume_weights"] <= TOL_RESUME and r["resume_pred"] <= TOL_RESUME
                         and r["resume_trace_equal"] and r["device_pred"] <= TOL_DEVICE)
            ok &= r["pass"]
            rows.append(r)
            print(json.dumps(r))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    info = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                tol_resume=TOL_RESUME, tol_device=TOL_DEVICE, rows=rows, passed=ok)
    out = Path(a.out) if a.out else Path("runs") / "parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1))
    print("PARITY", "PASS" if ok else "FAIL", "->", out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
