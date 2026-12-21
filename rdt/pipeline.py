"""One system under one run configuration: data, scales, and every trained model.

Models are trained on demand and cached in fresh, config-scoped run directories
(runs/<tag>/<env>/<method>/<hash>/final.pt). A final checkpoint is reused only if its
stored configuration hash matches; nothing is ever deleted.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, RunConfig, TrainOptions, hash_obj
from .data import Scales, load_seed_data, paired_data, train_tensors
from .envs import make_env
from .models import HOST, build
from .models.base import Batch, Dims
from .rng import key
from .tasks import training_tasks
from .train import TrainArrays, atomic_save, fit, load_final, resolve_device, run_dir_for, set_numerics

RUNS = Path(ROOT / "runs")


class SystemRun:
    def __init__(self, cfg: RunConfig, root=RUNS, opts: TrainOptions | None = None, log=print):
        self.cfg, self.root, self.opts, self.log = cfg, Path(root), opts or TrainOptions(), log
        # never train on combinations, except in E4 and E5 (CLAUDE.md rules)
        if cfg.extra_combos and "e4" not in cfg.tag:
            raise ValueError("combination training data is allowed only in E4 runs")
        if cfg.pair_tasks and "e5" not in cfg.tag:
            raise ValueError("pair training tasks are allowed only in E5 runs")
        set_numerics(self.opts.threads)
        self.device = resolve_device(self.opts.device)
        self.env = make_env(cfg.env)
        self.sds = [load_seed_data(cfg, s) for s in cfg.seeds]
        if cfg.extra_combos or cfg.pair_tasks:
            base = dataclasses.replace(cfg, extra_combos=0, pair_tasks=0, pair=None)
            self.scales = [Scales.fit(self.env, load_seed_data(base, s), cfg.N) for s in cfg.seeds]
        else:
            self.scales = [Scales.fit(self.env, sd, cfg.N) for sd in self.sds]
        e = self.env
        nx = e.feats(self.sds[0].q[:1], self.sds[0].v[:1]).shape[-1]
        self.dims = Dims(nx=nx, nxq=nx, m=e.m, d=e.d, k=e.k)
        self.train_lams = np.array(training_tasks(e.k, cfg.levels()))
        self._arrays = None
        self._models = {}

    # ------------------------------------------------------------------ data
    def arrays(self) -> TrainArrays:
        if self._arrays is None:
            self._arrays = TrainArrays([train_tensors(self.cfg, sd, sc) for sd, sc in zip(self.sds, self.scales)],
                                       self.device)
        return self._arrays

    def record(self) -> dict:
        return dict(config=self.cfg.to_dict(), config_hash=self.cfg.hash(), env=self.env.record(),
                    data_hashes={sd.seed: sd.hash() for sd in self.sds},
                    scale_hashes={sd.seed: sc.hash() for sd, sc in zip(self.sds, self.scales)},
                    scales={sd.seed: sc.to_dict() for sd, sc in zip(self.sds, self.scales)})

    # ------------------------------------------------------------------ models
    def run_dir(self, method, extra=None) -> Path:
        return run_dir_for(self.root, self.cfg, method, extra)

    def get(self, method: str, train=True, steps=None, **kw):
        """Trained seed-batched model. kw: r (camel), width overrides, lr (tuning)."""
        cache_key = (method, hash_obj(kw))
        if cache_key in self._models:
            return self._models[cache_key]
        extra = {k: v for k, v in kw.items()} or None
        rd = self.run_dir(method, extra)
        build_kw = dict(kw)
        if method.startswith("camel"):
            build_kw["n_tasks"] = len(self.train_lams)
        if method == "psd_v2_pair":
            build_kw["pair_idx"] = tuple(self.env.params.index(p) for p in self.cfg.pair)
        lr = build_kw.pop("lr", None)
        model = build(method, self.dims, self.cfg.seeds, self.cfg, **build_kw).to(self.device)
        spec = None
        if lr is not None:
            spec = dict(model.optimizer_spec(), lr=float(lr))
        if (rd / "final.pt").exists():
            rec = load_final(model, rd, self.cfg)
        elif not train:
            raise FileNotFoundError(f"no trained {method} in {rd}")
        else:
            rd.mkdir(parents=True, exist_ok=True)
            (rd / "config.json").write_text(json.dumps(dict(self.record(), method=method, kw=kw), indent=1, default=str))
            prepare = None
            arrays = self.arrays()
            if method == "rte_adapt":
                prepare = self._rte_prepare(self.get("ctx"))
            elif method == "rte_privileged":
                arrays, prepare = self._paired_arrays()
            elif method in ("cadm", "tmcl"):
                from .models.context_models import ContextSampler
                sampler = ContextSampler(arrays, self.cfg.seeds)
                prepare = lambda b, t: model.prepare(b, t, sampler)
            self.log(f"fit {self.cfg.env} {method} seeds {self.cfg.seeds} -> {rd}")
            rec = fit(model, arrays, self.cfg, rd, self.opts, prepare=prepare, steps=steps, optimizer_spec=spec,
                      log=self.log)
        model.fit_record = rec
        model.run_dir = rd
        self._models[cache_key] = model
        return model

    # RTE: anchors from a frozen single-edit model (ctx), tasks among nominal + singles
    def _rte_prepare(self, ctx):
        lams = torch.as_tensor(self.train_lams, dtype=torch.float32, device=self.device)
        T = len(lams)
        seeds = self.cfg.seeds

        def prepare(b: Batch, t: int):
            a = []
            for s in seeds:
                g = torch.Generator()
                g.manual_seed(key(int(s), "rte-anchors", t) & ((1 << 63) - 1))
                a.append(torch.randint(0, T, (2, b.x.shape[1]), generator=g))
            a = torch.stack(a)  # [E,2,B]
            if self.device.type == "cuda":   # async copy: the step loop does not wait for the GPU
                a = a.pin_memory()
            a = a.to(self.device, non_blocking=True)
            la1, la2 = lams[a[:, 0]], lams[a[:, 1]]
            with torch.no_grad():
                p = ctx.parts(b.x, b.xq, b.u)
                b.ya1, b.ya2 = ctx.apply(p, la1), ctx.apply(p, la2)
            b.d1, b.d2 = b.lam - la1, b.lam - la2

        return prepare

    def _paired_arrays(self):
        """Matched track: N shared inputs labelled at every training task (noisy)."""
        e, cfg = self.env, self.cfg
        X, XQ, U, Y = [], [], [], []
        for s, sc in zip(cfg.seeds, self.scales):
            pd = paired_data(cfg, s)
            X.append(sc.x(e, pd["q"], pd["v"]))
            XQ.append(sc.xq(e, pd["q"]))
            U.append(pd["u"].astype(np.float32))
            Y.append((sc.y(pd["y_raw"]) + cfg.noise_sd * pd["z"]).astype(np.float32))  # [T,N,d]
        dev = self.device

        class A:
            pass
        arr = A()
        arr.x = torch.as_tensor(np.stack(X), device=dev)
        arr.xq = torch.as_tensor(np.stack(XQ), device=dev)
        arr.u = torch.as_tensor(np.stack(U), device=dev)
        Yall = torch.as_tensor(np.stack(Y), device=dev)  # [E,T,N,d]
        arr.E, arr.R = arr.x.shape[:2]
        lams = torch.as_tensor(self.train_lams, dtype=torch.float32, device=dev)
        T = len(lams)

        def batch(idx):
            e = torch.arange(arr.E, device=idx.device)[:, None]
            return Batch(x=arr.x[e, idx], xq=arr.xq[e, idx], u=arr.u[e, idx], idx=idx, y=None, lam=None)
        arr.batch = batch
        seeds = cfg.seeds

        def prepare(b, t):
            a = []
            for s in seeds:
                g = torch.Generator()
                g.manual_seed(key(int(s), "rte-paired", t) & ((1 << 63) - 1))
                a.append(torch.randint(0, T, (3, b.idx.shape[1]), generator=g))
            a = torch.stack(a).to(dev)
            e = torch.arange(arr.E, device=dev)[:, None]
            b.y = Yall[e, a[:, 0], b.idx]
            b.ya1, b.ya2 = Yall[e, a[:, 1], b.idx], Yall[e, a[:, 2], b.idx]
            b.lam = lams[a[:, 0]]
            b.d1, b.d2 = b.lam - lams[a[:, 1]], b.lam - lams[a[:, 2]]
        return arr, prepare

    # ------------------------------------------------------------------ host baselines
    def host_input(self, sc: Scales, q, v, u):
        return np.concatenate([sc.x(self.env, q, v), np.asarray(u, np.float32)], -1)

    def get_host(self, method: str, train=True, n_basis=100, maml_lr=None, grad_accum=1, n_examples=20,
                 chunk=2000, steps=None):
        """List of per-seed host models (FEtransfer classes), trained with their own
        train_model on our data adapter, chunked for resumable checkpoints."""
        from .models.host import build_host_model, host, host_state, load_host_state
        from .models import reference_params
        if method not in HOST:
            raise KeyError(method)
        cfg = self.cfg
        steps = steps or cfg.steps
        extra = dict(n_basis=n_basis, maml_lr=maml_lr, grad_accum=grad_accum, n_examples=n_examples, steps=steps)
        ck = (method, hash_obj(extra))
        if ck in self._models:
            return self._models[ck]
        H = host()
        target = reference_params(self.dims, cfg.width, cfg.width_A)
        nin = self.dims.nx + self.dims.m
        models = []
        for s, sd, sc in zip(cfg.seeds, self.sds, self.scales):
            rd = run_dir_for(self.root, cfg, method, dict(extra, seed=s))
            model, info = build_host_model(method, nin, self.dims.d, self.dims.k, s, target, self.device,
                                           n_basis=n_basis, maml_lr=maml_lr, grad_accum=grad_accum,
                                           n_examples=n_examples)
            if (rd / "final.pt").exists():
                st = torch.load(rd / "final.pt", map_location=self.device, weights_only=False)
                if st["record"]["config_hash"] != cfg.hash():
                    raise RuntimeError(f"stale host checkpoint {rd}")
                model.load_state_dict(st["model"])
                model.fit_record = st["record"]
            elif not train:
                raise FileNotFoundError(rd)
            else:
                rd.mkdir(parents=True, exist_ok=True)
                tt = train_tensors(cfg, sd, sc)
                xin = np.concatenate([tt.x, tt.u], -1)
                F = 10 // grad_accum
                ds = H["RDTHostDataset"](xin, tt.y, tt.task, tt.lams, self.device, n_examples=n_examples,
                                         n_queries=max(1, cfg.batch // 10), n_functions=F, seed=s, method=method)
                done = 0
                ckpt = rd / "checkpoint.pt"
                if ckpt.exists():
                    blob = torch.load(ckpt, weights_only=False)
                    load_host_state(model, ds, blob["state"])
                    done = blob["done"]
                import time
                t0 = time.time()
                total = steps * grad_accum  # host epochs = updates * accumulation (as in host test.py)
                while done < total:
                    n = min(chunk * grad_accum, total - done)
                    model.train_model(ds, epochs=n, progress_bar=False)
                    done += n
                    if done < total:
                        atomic_save(dict(state=host_state(model, ds), done=done), ckpt)
                    self.log(f"  host {method} seed {s}: {done}/{total}")
                rec = dict(method=method, seed=s, config_hash=cfg.hash(), info=info, updates=steps,
                           seconds=time.time() - t0, functions_per_step=10, n_queries=max(1, cfg.batch // 10),
                           n_examples=n_examples, extra=extra)
                atomic_save(dict(model=model.state_dict(), record=rec), rd / "final.pt")
                (rd / "fit.json").write_text(json.dumps(rec, indent=1, default=str))
                model.fit_record = rec
            model.eval()
            models.append(model)
        self._models[ck] = models
        return models
