"""Hardware benchmark for choosing and documenting the GPU (no simulator, no outputs).

    python -m rdt.bench                      # all locally trained methods, Quad3D_fixg and Arm7
    python -m rdt.bench --steps 300 --envs Quad3D_fixg,ArmPayload_fixg,AUV,Arm7

Runs the exact training step of rdt/train.py (same numerics: FP32, TF32 off, per-seed
clipping, the method's optimizer) at the full budget shapes (5 seeds batched, width and
batch from plan.json) on random tensors, so the time per step equals the real one.
Reports ms/step, peak memory and the extrapolated training hours of the planned runs.
MuJoCo label throughput (CPU) is measured separately because data, panels, E6 and E7 are
CPU-bound. Host baselines (fe, maml, transformer, ctx_host) are not covered.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import torch

from .config import MAIN_SYSTEMS, RunConfig
from .envs import make_env
from .models import build
from .models.base import Batch, Dims
from .train import loss_per_seed, make_optimizer, per_seed_clip, resolve_device, set_numerics

LOCAL = ("psd_v2", "psd_v1", "lft", "add_quad", "add_linear", "ctx", "ctx_spd", "rte_adapt", "camel")


def dims_of(env_name):
    e = make_env(env_name)
    q, v, _ = e.sample(np.random.default_rng(0), 4)
    nx = e.feats(q, v).shape[-1]
    return Dims(nx=nx, nxq=nx, m=e.m, d=e.d, k=e.k)


def bench_method(method, cfg, dims, steps, device, warmup=20):
    E, B = len(cfg.seeds), cfg.batch
    kw = dict(r=dims.k, n_tasks=1 + 4 * dims.k) if method == "camel" else {}
    model = build(method, dims, cfg.seeds, cfg, **kw).to(device)
    anchor = build("ctx", dims, cfg.seeds, cfg).to(device) if method == "rte_adapt" else None
    opt, sch, _ = make_optimizer(model, cfg, steps + warmup)
    g = torch.Generator(device="cpu").manual_seed(0)
    R = lambda *s: torch.randn(*s, generator=g).to(device)
    b = Batch(x=R(E, B, dims.nx), xq=R(E, B, dims.nxq), u=R(E, B, dims.m), y=R(E, B, dims.d),
              lam=0.3 * R(E, B, dims.k), task=torch.randint(0, 1 + 4 * dims.k, (E, B), generator=g).to(device))
    n_params = sum(p[0].numel() for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def step():
        if anchor is not None:  # RTE: two frozen ctx anchor predictions per step, as in training
            with torch.no_grad():
                p = anchor.parts(b.x, b.xq, b.u)
                b.ya1, b.ya2 = anchor.apply(p, b.lam * 0), anchor.apply(p, b.lam * 0.5)
            b.d1, b.d2 = b.lam, b.lam * 0.5
        z, reg = model.forward_train(b)
        per, _ = loss_per_seed(model, z, b.y, reg, cfg)
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        per_seed_clip(model, 1.0)
        opt.step()
        if sch is not None:
            sch.step()
        return per

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        per = step()
    float(per.sum())  # sync
    ms = 1e3 * (time.perf_counter() - t0) / steps
    mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
    return dict(method=method, ms_per_step=ms, peak_memory_gb=mem, params_per_seed=n_params,
                full_run_hours=ms * cfg.steps / 3.6e6, finite=bool(torch.isfinite(per).all()))


def label_throughput(env_name, n=4000):
    e = make_env(env_name)
    q, v, u = e.sample(np.random.default_rng(1), n)
    lam = np.linspace(-.5, .5, e.k)
    t0 = time.perf_counter()
    e.f(q, v, u, lam)
    return n / (time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="Quad3D_fixg,Arm7")
    ap.add_argument("--methods", default=",".join(LOCAL))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    set_numerics(None)
    device = resolve_device(a.device)
    info = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                torch=torch.__version__, cuda=torch.version.cuda, cpus=os.cpu_count(), python=platform.python_version(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32)
    print(json.dumps(info))
    rows = []
    for env in a.envs.split(","):
        cfg = RunConfig.for_env(env)
        dims = dims_of(env)
        lps = label_throughput(env)
        print(f"\n{env}: seeds {len(cfg.seeds)}, width {cfg.width}, batch {cfg.batch}, steps {cfg.steps}; "
              f"MuJoCo labels/s (1 CPU core) {lps:,.0f}")
        for m in a.methods.split(","):
            r = bench_method(m, cfg, dims, a.steps, device)
            r.update(env=env, labels_per_s=lps)
            rows.append(r)
            mem = f"{r['peak_memory_gb']:.2f} GB" if r["peak_memory_gb"] is not None else "-"
            print(f"  {m:11s} {r['ms_per_step']:8.2f} ms/step  {mem:>9s}  {r['params_per_seed']:>8d} params/seed  "
                  f"full run (5 seeds) {r['full_run_hours']:.2f} h")
    tot = {}
    for r in rows:
        tot[r["env"]] = tot.get(r["env"], 0) + r["full_run_hours"]
    print("\nSum of one full fit per listed method:", {k: round(v, 2) for k, v in tot.items()}, "hours")
    heads = sum(r["full_run_hours"] for r in rows if r["method"] in ("psd_v2", "psd_v1", "lft"))
    print(f"Three heads on the benchmarked systems: {heads:.2f} h "
          f"(the dev gate needs all four main systems; benchmark them with --envs)")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(info=info, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
