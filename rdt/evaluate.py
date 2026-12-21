"""Per-task evaluation records and companion diagnostics.

Record fields (one row per run x split x method x seed x task x mode x context size):
run_id, split, method, track, env, seed, task_id, lam, edits, stratum, weight, n_ctx, mode,
panel_hash, n_query, rmse, lam_mae, status, ckpt_hash, config_hash.

RMSE of a task = sqrt(sum_{i,r} (yhat - y)^2 / (Q d)) over every query of the panel; no
outcome filter. A simulation panel that is invalid is marked ``invalid_panel`` for every
method before scoring; a nonfinite model output is ``model_failure`` (kept, never dropped).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import hash_obj
from .data import load_panel
from .methods import obtain, parse
from .predictors import (CamelPhiPredictor, CamelShotPredictor, DescriptorPredictor, HostPredictor, PanelTensors,
                         RtePredictor, SpanPredictor, SplitSearchPredictor, interaction_diagnostics, rule_predictions)

FIELDS = ["run_id", "split", "method", "track", "env", "seed", "task_id", "lam", "edits", "stratum", "weight", "n_ctx",
          "mode", "panel_hash", "n_query", "rmse", "lam_mae", "status", "ckpt_hash", "config_hash"]
DIAG_FIELDS = ["run_id", "split", "method", "env", "seed", "task_id", "mode", "n_ctx", "name", "value"]

DESCRIPTOR_MODELS = ("psd_v2", "psd_v1", "lft", "lftx", "add_quad", "add_linear", "ctx", "ctx_spd", "psd_v2_pair")


class Recorder:
    def __init__(self):
        self.rows, self.diags = [], []

    def add(self, sysrun, split, method, track, pt, preds, mode="zero", n_ctx=0, lam_hat=None, ckpt="", extra=None):
        """preds [E,T,Q,d] tensor (or None for a failed run)."""
        y = pt.y
        E, T = pt.E, pt.Tn
        if preds is not None:
            preds = preds.to(y.dtype)
            finite = torch.isfinite(preds).all(-1).all(-1)
            rmse = ((preds - y).square().sum((-1, -2)) / (pt.Q * y.shape[-1])).sqrt()
        for e in range(E):
            seed = sysrun.cfg.seeds[e]
            panel = pt.panels[e]
            run_id = hash_obj([sysrun.cfg.hash(), method, split, seed, mode, n_ctx, extra or {}], 12)
            for t, task in enumerate(panel.tasks):
                if not bool(pt.valid[e, t]):
                    status, val = "invalid_panel", float("nan")
                elif preds is None:
                    status, val = "failed", float("nan")
                elif not bool(finite[e, t]):
                    status, val = "model_failure", float("nan")
                else:
                    status, val = "ok", float(rmse[e, t])
                mae = float("nan")
                if lam_hat is not None:
                    mae = float((lam_hat[e, t] - pt.lam[e, t]).abs().mean())
                self.rows.append(dict(run_id=run_id, split=split, method=method, track=track, env=sysrun.cfg.env,
                                      seed=seed, task_id=task["task_id"], lam=json.dumps(list(task["lam"])),
                                      edits=task["edits"], stratum=task.get("stratum", ""),
                                      weight=task.get("weight", float("nan")), n_ctx=n_ctx, mode=mode,
                                      panel_hash=pt.hash[e], n_query=pt.Q, rmse=val, lam_mae=mae, status=status,
                                      ckpt_hash=ckpt, config_hash=sysrun.cfg.hash()))

    def diag(self, sysrun, split, method, pt, name, values, mode="zero", n_ctx=0):
        """values [E,T] tensor/array."""
        v = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
        for e in range(pt.E):
            seed = sysrun.cfg.seeds[e]
            run_id = hash_obj([sysrun.cfg.hash(), method, split, seed, mode, n_ctx, {}], 12)
            for t, task in enumerate(pt.panels[e].tasks):
                self.diags.append(dict(run_id=run_id, split=split, method=method, env=sysrun.cfg.env, seed=seed,
                                       task_id=task["task_id"], mode=mode, n_ctx=n_ctx, name=name,
                                       value=float(v[e, t])))

    def write(self, path: Path, append=True):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for rows, fields, p in ((self.rows, FIELDS, path), (self.diags, DIAG_FIELDS, path.with_name(path.stem + "_diag.csv"))):
            new = not p.exists() or not append
            with open(p, "a" if append else "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new:
                    w.writeheader()
                w.writerows(rows)


def rmse_of(pred, y, Q):
    return ((pred - y).square().sum((-1, -2)) / (Q * y.shape[-1])).sqrt()


def panel_tensors(sysrun, split, tasks, **kw) -> PanelTensors:
    """``tasks`` is a task list shared by all seeds or a callable seed -> task list."""
    panels = [load_panel(sysrun.cfg.env, s, split, tasks(s) if callable(tasks) else tasks, **kw)
              for s in sysrun.cfg.seeds]
    return PanelTensors(panels, sysrun.scales, sysrun.env, sysrun.device)


def ckpt_of(obj):
    if isinstance(obj, list):
        return hash_obj([getattr(m, "fit_record", {}).get("config_hash", "") for m in obj], 12)
    return getattr(obj, "fit_record", {}).get("state_hash", "")


# --------------------------------------------------------------------------- zero-shot (Group A)

def evaluate_zero(sysrun, split, pt: PanelTensors, methods, rec: Recorder, heads_for_rules=(), lam=None,
                  mode="zero", tuned=None, n_orders=24, diagnostics=True):
    """Known-descriptor evaluation. ``lam`` overrides the descriptor (E9). Returns rec."""
    for method in methods:
        kind, base, kw = parse(method)
        try:
            obj = obtain(sysrun, method, tuned)
        except FileNotFoundError:
            rec.add(sysrun, split, method, "primary", pt, None, mode=mode)
            continue
        if kind == "local" and base in DESCRIPTOR_MODELS:
            pred = DescriptorPredictor(obj).zero(pt, lam)
            if obj.operator and diagnostics:
                diag = {}
                p = obj.parts(pt.x, pt.xq, pt.u)
                L = pt.lam if lam is None else lam
                for t in range(pt.Tn):
                    for name, v in obj.diagnostics(p, L[:, t:t + 1].expand(-1, pt.Q, -1)).items():
                        diag.setdefault(name, []).append(v.median(-1).values)
                for name, v in diag.items():
                    rec.diag(sysrun, split, method, pt, f"median_{name}", torch.stack(v, 1), mode=mode)
        elif base == "rte_adapt":
            pred = RtePredictor(obj, obtain(sysrun, "ctx", tuned), sysrun.train_lams).zero(pt, lam)
        elif kind == "camel_phi":
            pred = CamelPhiPredictor(obj, sysrun.train_lams).zero(pt, lam)
        elif base == "ctx_host":
            pred = HostPredictor("ctx_host", obj).zero(pt, lam)
        else:
            raise KeyError(f"{method} has no zero-shot entry")
        rec.add(sysrun, split, method, "primary", pt, pred, mode=mode, ckpt=ckpt_of(obj))
    # composition rules and privileged diagnostics on each head's own checkpoint
    for head_name in heads_for_rules:
        head = sysrun.get(head_name, train=False)
        rules = rule_predictions(head, pt, n_orders=n_orders) if lam is None else None
        if rules is None:
            continue
        ck = ckpt_of(head)
        rec.add(sysrun, split, f"same_sum:{head_name}", "primary", pt, rules["same_sum"], mode=mode, ckpt=ck)
        # chain: error averaged over orders, plus the best order chosen with test labels (privileged)
        E, T = pt.E, pt.Tn
        avg = torch.empty(E, T, device=pt.device)
        best = torch.empty(E, T, device=pt.device)
        nord = torch.empty(E, T, device=pt.device)
        for t, preds in enumerate(rules["chains"]):
            errs = torch.stack([rmse_of(z, pt.y[:, t], pt.Q) for z in preds])     # [O,E]
            avg[:, t], best[:, t], nord[:, t] = errs.mean(0), errs.min(0).values, len(preds)
        _add_scores(rec, sysrun, split, f"same_chain:{head_name}", "primary", pt, avg, mode, ck)
        _add_scores(rec, sysrun, split, f"same_chain_best:{head_name}", "privileged", pt, best, mode, ck)
        rec.diag(sysrun, split, f"same_chain:{head_name}", pt, "n_orders", nord)
        inter = interaction_diagnostics(head, pt)
        rec.diag(sysrun, split, head_name, pt, "recompose_err_fp64", inter["recompose_err"])
        rec.add(sysrun, split, f"exact_singles_op:{head_name}", "privileged", pt, inter["exact_singles_op"].float(),
                mode=mode, ckpt=ck)
    if heads_for_rules and lam is None:
        inter = interaction_diagnostics(sysrun.get(heads_for_rules[0], train=False), pt)
        rec.add(sysrun, split, "exact_sum", "privileged", pt, inter["exact_sum"].float(), mode=mode)
    return rec


def _add_scores(rec, sysrun, split, method, track, pt, scores, mode, ck):
    """Add precomputed per-task RMSE values [E,T] (used for order-averaged chain error)."""
    fake = torch.zeros(pt.E, pt.Tn, pt.Q, pt.y.shape[-1], device=pt.device)
    start = len(rec.rows)
    rec.add(sysrun, split, method, track, pt, fake + pt.y, mode=mode, ckpt=ck)
    for i, row in enumerate(rec.rows[start:]):
        e, t = divmod(i, pt.Tn)
        if row["status"] == "ok":
            v = float(scores[e, t])
            row["rmse"] = v
            if not np.isfinite(v):
                row["status"] = "model_failure"


# --------------------------------------------------------------------------- n-shot (Group B)

def evaluate_shot(sysrun, split, pt: PanelTensors, methods, rec: Recorder, shots=(3, 5, 10, 20), tuned=None,
                  split_head="psd_v2"):
    for method in methods:
        if method in ("split_search", "span"):
            src = split_head if method == "split_search" else "add_quad"
        else:
            src = method
        try:
            obj = obtain(sysrun, src, tuned)
        except FileNotFoundError:
            for n in shots:
                rec.add(sysrun, split, method, "primary", pt, None, mode="nshot", n_ctx=n)
            continue
        kind, base, kw = parse(src)
        for n in shots:
            lam_hat, st = None, {}
            if method == "split_search":
                pred, lam_hat, st = SplitSearchPredictor(obj, sysrun.cfg.levels()).shot(pt, n)
            elif method == "span":
                pred, _, _ = SpanPredictor(obj).shot(pt, n)
            elif kind == "local" and base in DESCRIPTOR_MODELS:
                pred, lam_hat, st = DescriptorPredictor(obj).shot(pt, n)
                rec.diag(sysrun, split, method, pt, "gn_rejected_steps", st["gn_rejected"], mode="nshot", n_ctx=n)
            elif kind == "camel":
                pred, _, _ = CamelShotPredictor(obj).shot(pt, n)
            elif kind == "local" and base in ("cadm", "tmcl"):
                pred = obj.shot(pt, n)
            elif kind == "host" and base != "ctx_host":
                pred, _, _ = HostPredictor(base, obj).shot(pt, n)
            else:
                raise KeyError(f"{method} has no n-shot entry")
            rec.add(sysrun, split, method, "primary", pt, pred, mode="nshot", n_ctx=n, lam_hat=lam_hat,
                    ckpt=ckpt_of(obj))
    return rec
