"""Canonical method IDs -> trained objects, and the axis-validation tuning grid.

Method ID grammar (never renamed in tables):
    psd_v2 psd_v1 lft lftx add_quad add_linear ctx ctx_spd psd_v2_pair   local descriptor models
    rte_adapt rte_privileged                                             RTE (adapted / privileged)
    cadm tmcl                                                            CaDM, T-MCL (adapted, n-shot only)
    camel_r{r}  camel_phi_r{r}                                           CAMEL n-shot / calibrated
    ctx_host fe_b{n} maml1 maml5 transformer                             host (FEtransfer) classes
Tuned hyperparameters live in <run root>/tuning/<env>.json and are applied by ``obtain``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LOCAL = ("psd_v2", "psd_v1", "lft", "lftx", "add_quad", "add_linear", "ctx", "ctx_spd", "psd_v2_pair",
         "rte_adapt", "rte_privileged", "cadm", "tmcl")
DEFAULT_LR = {"rte_adapt": 1e-3, "rte_privileged": 1e-3, "camel": 5e-3}
# upstream MAML inner rates are keyed by dataset; the MuJoCo Ant entry is the upstream default here
MAML_DEFAULT = {"maml1": 0.005, "maml5": None}
LR_FACTORS = (0.3, 3.0)        # at most two extra learning rates per external method
FE_SMALL_GRID = (20, 50)       # candidates for the 'smaller' basis count (100 is always reported)


def parse(method: str):
    if method in LOCAL:
        return "local", method, {}
    m = re.fullmatch(r"camel(_phi)?_r(\d+)", method)
    if m:
        return ("camel_phi" if m.group(1) else "camel"), "camel", dict(r=int(m.group(2)))
    m = re.fullmatch(r"fe_b(\d+)", method)
    if m:
        return "host", "fe", dict(n_basis=int(m.group(1)))
    if method in ("ctx_host", "maml1", "maml5", "transformer"):
        return "host", method, {}
    raise KeyError(f"unknown method id {method!r}")


def tuning_path(root: Path, env: str) -> Path:
    return Path(root) / "tuning" / f"{env}.json"


def load_tuning(root: Path, env: str) -> dict:
    p = tuning_path(root, env)
    return json.loads(p.read_text())["chosen"] if p.exists() else {}


def maml_default(method: str):
    from .models.host import host
    if MAML_DEFAULT.get(method) is not None:
        return MAML_DEFAULT[method]
    return host()["MAML_LR"][method.upper()]["MujoCoAntDataset"]


def obtain(sysrun, method: str, tuned: dict | None = None, train=False):
    """Trained object(s) for a method ID. ``train=False`` raises FileNotFoundError when the
    fit is missing (the evaluation then records the cells as failed)."""
    tuned = tuned or {}
    kind, base, kw = parse(method)
    kw = dict(kw, **tuned.get(method if kind != "camel_phi" else f"camel_r{kw['r']}", {}))
    if kind == "local":
        if base in ("rte_adapt", "rte_privileged"):
            sysrun.get("ctx", train=train, **tuned.get("ctx", {}))
        return sysrun.get(base, train=train, **kw)
    if kind in ("camel", "camel_phi"):
        return sysrun.get("camel", train=train, **kw)
    if base.startswith("maml"):
        kw.setdefault("maml_lr", maml_default(base))
    return sysrun.get_host(base, train=train, **kw)


def tuning_candidates(method: str) -> list[dict]:
    kind, base, kw = parse(method)
    if kind == "camel" or base in ("rte_adapt",):
        lr0 = DEFAULT_LR[base]
        return [{}] + [dict(lr=lr0 * f) for f in LR_FACTORS]
    if base.startswith("maml"):
        lr0 = maml_default(base)
        return [dict(maml_lr=lr0)] + [dict(maml_lr=lr0 * f) for f in LR_FACTORS]
    return [{}]
