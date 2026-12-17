"""Seed-batched training with exact resume.

Per seed: loss = 2 * mean Huber(delta=3) + reg_weight * penalty (ours and local proxies)
or the method's upstream MSE. Seed losses are summed, each seed's gradient norm is clipped
at 1 separately, AdamW(lr 2e-3, wd 1e-5) + OneCycle(max_lr 2e-3, pct_start 0.05).

Determinism: minibatch indices of step t for seed s come from the keyed CPU stream
(s, 'minibatch', t), shared by every method, so heads see the same samples; a seed trained
alone, in a reordered batch, on CPU or GPU, or after a resume sees identical minibatches.
Checkpoints hold weights, optimizer, scheduler and step, written atomically.
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import RunConfig, TrainOptions, canonical_json, sha256_bytes
from .models.base import Batch, BatchedModel
from .models.common import param_order
from .rng import key

ONECYCLE_DEFAULTS = dict(anneal_strategy="cos", div_factor=25.0, final_div_factor=1e4, three_phase=False,
                         cycle_momentum=True, base_momentum=0.85, max_momentum=0.95)


def set_numerics(threads=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if threads:
        torch.set_num_threads(int(threads))


def resolve_device(opt: str) -> torch.device:
    if opt == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(opt)


def atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def state_hash(model: torch.nn.Module) -> str:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return sha256_bytes(buf.getvalue())[:16]


def minibatch_indices(seeds, step: int, rows: int, B: int) -> torch.Tensor:
    out = []
    for s in seeds:
        g = torch.Generator()
        g.manual_seed(key(int(s), "minibatch", step) & ((1 << 63) - 1))
        out.append(torch.randint(0, rows, (B,), generator=g))
    return torch.stack(out)


def per_seed_clip(model: BatchedModel, max_norm=1.0):
    ps = [p for p in model.parameters() if p.grad is not None]
    sq = torch.stack([p.grad.detach().square().flatten(1).sum(1) for p in ps]).sum(0)
    norm = sq.sqrt()
    c = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for p in ps:
        p.grad.mul_(c.view(-1, *([1] * (p.grad.dim() - 1))))
    return norm


def make_optimizer(model: BatchedModel, cfg: RunConfig, steps: int, spec=None):
    spec = spec or model.optimizer_spec()
    params = list(model.parameters())
    if spec["kind"] == "adamw_onecycle":
        lr = spec.get("lr", cfg.lr)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=spec.get("weight_decay", cfg.weight_decay))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                  pct_start=spec.get("pct_start", cfg.pct_start), **ONECYCLE_DEFAULTS)
    elif spec["kind"] == "adam":
        opt = torch.optim.Adam(params, lr=spec["lr"], weight_decay=spec.get("weight_decay", 0.0))
        sch = None
    else:
        raise KeyError(spec["kind"])
    return opt, sch, dict(spec, onecycle_defaults=ONECYCLE_DEFAULTS if sch is not None else None)


class TrainArrays:
    """Stacked per-seed training tensors [E,R,...] on the device."""

    def __init__(self, tts, device):
        st = lambda a: torch.as_tensor(np.stack(a), device=device)
        self.x = st([t.x for t in tts]).float()
        self.xq = st([t.xq for t in tts]).float()
        self.u = st([t.u for t in tts]).float()
        self.y = st([t.y for t in tts]).float()
        self.lam = st([t.lam for t in tts]).float()
        self.task = st([t.task for t in tts]).long()
        self.lams = st([t.lams for t in tts]).float()
        self.E, self.R = self.x.shape[:2]

    def batch(self, idx):
        e = torch.arange(self.E, device=idx.device)[:, None]
        return Batch(x=self.x[e, idx], xq=self.xq[e, idx], u=self.u[e, idx], y=self.y[e, idx],
                     lam=self.lam[e, idx], task=self.task[e, idx], idx=idx)


def loss_per_seed(model: BatchedModel, z, y, reg, cfg: RunConfig):
    if model.loss == "huber":
        data = 2 * F.huber_loss(z, y, delta=cfg.huber_delta, reduction="none").flatten(1).mean(1)
        return data + cfg.reg_weight * reg, data
    data = (z - y).square().flatten(1).mean(1)
    return data, data


def fit(model: BatchedModel, arrays: TrainArrays, cfg: RunConfig, run_dir: Path, opts: TrainOptions,
        prepare=None, steps=None, optimizer_spec=None, log=print) -> dict:
    """Train ``model`` in place. ``prepare(batch, step)`` may add fields (e.g. RTE anchors)."""
    set_numerics(opts.threads)
    steps = steps or cfg.steps
    device = arrays.x.device
    run_dir = Path(run_dir)
    ckpt = run_dir / "checkpoint.pt"
    opt, sch, opt_rec = make_optimizer(model, cfg, steps, optimizer_spec)
    start, trace, t_used = 0, [], 0.0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=False)
        if s["config_hash"] != cfg.hash() or s["method"] != model.method or list(s["seeds"]) != list(model.seeds):
            raise RuntimeError(f"checkpoint in {run_dir} belongs to another run")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        if sch is not None:
            sch.load_state_dict(s["sched"])
        start, trace, t_used = s["step"], s["trace"], s["seconds"]
        log(f"resume {model.method} at step {start}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    model.train()
    for t in range(start, steps):
        idx = minibatch_indices(model.seeds, t, arrays.R, cfg.batch).to(device)
        b = arrays.batch(idx)
        if prepare is not None:
            prepare(b, t)
        z, reg = model.forward_train(b)
        per, data = loss_per_seed(model, z, b.y, reg, cfg)
        if not torch.isfinite(per).all():
            raise FloatingPointError(f"nonfinite loss at step {t}: {per.tolist()}")
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        gnorm = per_seed_clip(model, 1.0)
        opt.step()
        if sch is not None:
            sch.step()
        if (t + 1) % opts.log_every == 0 or t == steps - 1:
            trace.append(dict(step=t + 1, loss=per.detach().cpu().tolist(), data=data.detach().cpu().tolist(),
                              grad_norm=gnorm.cpu().tolist()))
            log(f"  {model.method} step {t + 1}/{steps} loss {np.mean(trace[-1]['loss']):.4f}")
        if opts.checkpoint_every and (t + 1) % opts.checkpoint_every == 0 and t + 1 < steps:
            atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(),
                             sched=sch.state_dict() if sch is not None else None, step=t + 1, trace=trace,
                             seconds=t_used + time.time() - t0, config_hash=cfg.hash(), method=model.method,
                             seeds=list(model.seeds)), ckpt)
    model.eval()
    seconds = t_used + time.time() - t0
    rec = dict(method=model.method, seeds=list(model.seeds), steps=steps, updates=steps, batch=cfg.batch,
               seconds=seconds, ms_per_step=1e3 * seconds / max(1, steps - start) if steps > start else None,
               peak_memory_gb=(torch.cuda.max_memory_allocated(device) / 2 ** 30) if device.type == "cuda" else None,
               final_loss=trace[-1]["loss"] if trace else None, trace=trace, optimizer=opt_rec,
               param_order=param_order(model), describe=model.describe(), state_hash=state_hash(model),
               config=cfg.to_dict(), config_hash=cfg.hash(), device=str(device), torch=torch.__version__)
    atomic_save(dict(model=model.state_dict(), record=rec), run_dir / "final.pt")
    (run_dir / "fit.json").write_text(json.dumps(rec, indent=1, default=str))
    if ckpt.exists():
        os.replace(ckpt, run_dir / "checkpoint.last.pt")  # keep, never delete user output
    return rec


def load_final(model: BatchedModel, run_dir: Path, cfg: RunConfig, map_location=None) -> dict:
    s = torch.load(Path(run_dir) / "final.pt", map_location=map_location or model.device, weights_only=False)
    rec = s["record"]
    if rec["config_hash"] != cfg.hash():
        raise RuntimeError(f"final.pt in {run_dir} has config {rec['config_hash']} != {cfg.hash()}")
    expected = [(n, tuple(sh)) for n, sh in rec["param_order"]]
    got = param_order(model)
    if [(n, tuple(sh)) for n, sh in got] != expected:
        raise RuntimeError("parameter order differs from the checkpoint")
    model.load_state_dict(s["model"])
    model.eval()
    if state_hash(model) != rec["state_hash"]:
        raise RuntimeError("checkpoint hash mismatch")
    return rec


def run_dir_for(root: Path, cfg: RunConfig, method: str, extra: dict | None = None) -> Path:
    tag = cfg.hash() if not extra else sha256_bytes(canonical_json([cfg.hash(), extra]).encode())[:16]
    return Path(root) / cfg.tag / cfg.env / method / tag
