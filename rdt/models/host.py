"""Adapter to the FEtransfer baselines (external/FEtransfer @ d1350280) with
FunctionEncoder==0.1.1 installed in external/fe011.

The host repository of this project is the FunctionEncoder 0.2.0 library itself, whose
API differs (no ``n_functions``). The FEtransfer algorithms are therefore imported with
the 0.1.1 package placed first on ``sys.path``; importing them after the 0.2.0 package
was imported in the same process is refused.

Data adapter (BASELINES.md, host traps):
1. ``RDTHostDataset.sample`` draws functions from ALL stored training tasks (the host's
   MujoCoAntDataset only drew from the first ``n_functions``).
2. FunctionEncoder 0.1.1 is used (0.1.0 rejects ``optimizer``, 0.2.0 rejects ``n_functions``).
3. Inputs are [legacy (q,v) features, u]; outputs are normalized one-step accelerations
   with the training-only scales shared by every method (not next states).
4. Only the 1+4k single-edit training tasks are used; no combination tasks are added.
"""
from __future__ import annotations

import io
import os
import sys
from functools import lru_cache

import numpy as np
import torch

from ..config import ROOT
from ..rng import key, torch_generator

FET_DIR = ROOT / "external" / "FEtransfer"
FE011_DIR = ROOT / "external" / "fe011"
FET_COMMIT = "d1350280ea1a8cde1ba0c2ac22ef2b1b2e50f9c6"
HOST_ALGS = {"fe": "FE", "maml1": "MAML1", "maml5": "MAML5", "transformer": "Transformer", "ctx_host": "Oracle"}


@lru_cache(maxsize=1)
def host():
    if not (FET_DIR / "src" / "algs" / "get_model.py").exists() or not (FE011_DIR / "FunctionEncoder").exists():
        raise FileNotFoundError("external/FEtransfer or external/fe011 missing: run `python -m rdt setup-external`")
    loaded = sys.modules.get("FunctionEncoder")
    if loaded is not None and not str(getattr(loaded, "__file__", "")).startswith(str(FE011_DIR)):
        raise RuntimeError("FunctionEncoder (0.2.0, this repository) already imported; host baselines need 0.1.1. "
                           "Run host baselines in a fresh process.")
    for p in (str(FET_DIR), str(FE011_DIR)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import FunctionEncoder  # noqa: F401  (0.1.1)
    if not str(FunctionEncoder.__file__).startswith(str(FE011_DIR)):
        raise RuntimeError(f"wrong FunctionEncoder imported: {FunctionEncoder.__file__}")
    from FunctionEncoder import BaseDataset
    from src.algs import get_model as gm
    from src.algs.MAML import MAML_INTERNAL_LEARNING_RATE
    from src.algs.Oracle import Oracle

    class RDTHostDataset(BaseDataset):
        """One seed's single-edit training data as a host meta-learning dataset."""

        def __init__(self, x, y, task, lams, device, n_examples, n_queries, n_functions=10, seed=0, method=""):
            x = torch.as_tensor(x, dtype=torch.float32)
            super().__init__(input_size=(x.shape[-1],), output_size=(y.shape[-1],), data_type="deterministic",
                             n_functions=n_functions, n_examples=n_examples, n_queries=n_queries, device=str(device))
            self.x = x.to(device)
            self.y = torch.as_tensor(y, dtype=torch.float32, device=device)
            task = np.asarray(task)
            self.n_tasks = int(task.max()) + 1
            rows = [np.flatnonzero(task == t) for t in range(self.n_tasks)]
            width = max(len(r) for r in rows)
            idx = np.zeros((self.n_tasks, width), dtype=np.int64)
            for t, r in enumerate(rows):
                idx[t, :len(r)] = r
            self.rows = torch.as_tensor(idx, device=device)
            self.counts = torch.as_tensor([len(r) for r in rows], device=device)
            self.lams = torch.as_tensor(np.asarray(lams), dtype=torch.float32, device=device)
            self.oracle_size = self.lams.shape[-1]
            self.gen = torch_generator(seed, "host-minibatch", method, device=device)

        def sample(self):
            F, ne, nq = self.n_functions, self.n_examples, self.n_queries
            fi = torch.randint(0, self.n_tasks, (F,), device=self.device, generator=self.gen)  # all tasks
            score = torch.rand(F, self.rows.shape[1], device=self.device, generator=self.gen)
            score = torch.where(torch.arange(self.rows.shape[1], device=self.device) < self.counts[fi, None], score, -1.)
            pick = score.topk(ne + nq, dim=1).indices
            r = torch.gather(self.rows[fi], 1, pick)
            ex, q = r[:, :ne], r[:, ne:]
            return self.x[ex], self.y[ex], self.x[q], self.y[q], {"oracle_inputs": self.lams[fi]}

        def state(self):
            return self.gen.get_state()

        def set_state(self, s):
            self.gen.set_state(s)

    return dict(BaseDataset=BaseDataset, get_model=gm.get_model, get_hidden_size=gm.get_hidden_size,
                get_number_params=gm.get_number_params, MAML_LR=MAML_INTERNAL_LEARNING_RATE, Oracle=Oracle,
                RDTHostDataset=RDTHostDataset, FunctionEncoder=sys.modules["FunctionEncoder"])


class RDTHostDataset:  # noqa: N801  (name is the MAML rate-table key)
    """Minimal dataset description for host get_hidden_size/get_model."""

    def __init__(self, nin, d, k, n_examples):
        self.input_size, self.output_size = (nin,), (d,)
        self.oracle_size, self.n_examples = k, n_examples
        self.data_type = "deterministic"


def build_host_model(method: str, nin: int, d: int, k: int, seed: int, target_params: int, device,
                     n_basis=100, n_layers=6, n_heads=5, n_examples=20, maml_lr=None, grad_accum=1):
    """One host model for one seed, sized to ~target_params with the host's own search."""
    H = host()
    alg = HOST_ALGS[method]
    probe = RDTHostDataset(nin, d, k, n_examples)
    if alg.startswith("MAML"):
        if maml_lr is None:
            raise ValueError("MAML internal learning rate must be chosen on axis validation")
        H["MAML_LR"][alg]["RDTHostDataset"] = float(maml_lr)
    hidden = H["get_hidden_size"](alg, probe, target_params, n_basis, n_layers, n_heads)
    torch.manual_seed(key(seed, "init", "host", method, n_basis) & ((1 << 63) - 1))
    maml_steps = int(alg.split("MAML")[1]) if alg.startswith("MAML") else 0
    model = H["get_model"](alg, probe, n_basis, n_layers, n_heads, hidden, maml_steps=maml_steps,
                           maml_internal_learning_rate=maml_lr, device=str(device), gradient_accumulation=grad_accum)
    return model, dict(alg=alg, hidden_size=hidden, n_basis=n_basis, n_layers=n_layers, n_heads=n_heads,
                       params=H["get_number_params"](model), maml_lr=maml_lr, grad_accum=grad_accum)


def host_state(model, dataset) -> bytes:
    buf = io.BytesIO()
    torch.save(dict(model=model.state_dict(), opt=model.opt.state_dict(), data_rng=dataset.state(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), buf)
    return buf.getvalue()


def load_host_state(model, dataset, blob: bytes):
    # on the CPU: RNG states must stay CPU tensors, and load_state_dict moves the rest to the model's device
    s = torch.load(io.BytesIO(blob), weights_only=False, map_location="cpu")
    model.load_state_dict(s["model"])
    model.opt.load_state_dict(s["opt"])
    dataset.set_state(s["data_rng"])
    torch.set_rng_state(s["torch_rng"])
    if s.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda_rng"])


def host_predict(method, model, ex, ey, xs, lam=None):
    """Host predict_from_examples. ex [F,n,nin], ey [F,n,d], xs [F,Q,nin]."""
    if method == "ctx_host":
        with torch.no_grad():
            return model.predict_from_examples(ex, ey, xs, info={"oracle_inputs": lam})
    if method.startswith("maml"):
        with torch.enable_grad():
            return model.predict_from_examples(ex, ey, xs).detach()
    with torch.no_grad():
        return model.predict_from_examples(ex, ey, xs, method="least_squares")


def versions() -> dict:
    H = host()
    fe = H["FunctionEncoder"]
    return dict(FEtransfer_commit=FET_COMMIT, FunctionEncoder_path=os.path.dirname(fe.__file__),
                FunctionEncoder_version="0.1.1")
