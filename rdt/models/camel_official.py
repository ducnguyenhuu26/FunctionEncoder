"""Loader for the official CAMEL classes (external/CAMEL at the pinned commit).

Only models/metamodel.py and models/camel.py are loaded: models/__init__ imports MAML
(learn2learn) and CoDA (hypnettorch), which are not needed and did not build on
Python 3.12 (BASELINES.md, trap 5).
"""
from __future__ import annotations

import importlib.util
import sys
import types
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..config import ROOT

CAMEL_DIR = ROOT / "external" / "CAMEL"
CAMEL_COMMIT = "44ad224729316d5e85a3e3dd65da01e3189a7321"


@lru_cache(maxsize=1)
def official():
    if not (CAMEL_DIR / "models" / "camel.py").exists():
        raise FileNotFoundError("external/CAMEL missing: run `python -m rdt setup-external`")
    saved = {k: sys.modules.get(k) for k in ("models", "models.metamodel")}
    try:
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(CAMEL_DIR / "models")]
        sys.modules["models"] = pkg
        mods = {}
        for name in ("metamodel", "camel"):
            spec = importlib.util.spec_from_file_location(f"models.{name}", CAMEL_DIR / "models" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"models.{name}"] = mod
            spec.loader.exec_module(mod)
            mods[name] = mod
        return SimpleNamespace(CAMEL=mods["camel"].CAMEL, TaskLinearModel=mods["camel"].TaskLinearModel)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop("models.camel", None)


def calibrate_transform(W, W_star: np.ndarray) -> np.ndarray:
    """Call the official CAMEL.calibrate on a CPU shadow holding the trained task vectors.
    Returns transform [r_star, r]; the calibrated model uses w = transform^T w_star."""
    import torch
    W = W.detach().cpu() if hasattr(W, "detach") else torch.as_tensor(W)
    shadow = SimpleNamespace(W=W, V=torch.nn.Identity(), r=W.shape[1])
    return np.asarray(official().CAMEL.calibrate(shadow, np.asarray(W_star, dtype=np.float64)), dtype=np.float64)
