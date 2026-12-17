"""Training data, output scales, feature standardization, query panels and contexts.

Conventions
-----------
* Target y = S^-1 (v+ - v)/dt, S diagonal = clean std of the first nominal training
  block + 1e-6, not centred. Ext systems use their declared derivative.
* Training labels carry noise N(0, 0.05^2) in normalized units. Query labels are clean.
  Context labels carry the same noise.
* Panels store raw (unnormalized) labels and standard-normal noise draws, so they do not
  depend on any fitted quantity; normalization happens on load.
* Every array comes from a keyed stream (rdt.rng), so a seed computed alone, reordered or
  resumed produces identical bytes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ROOT, RunConfig, hash_obj, plan, sha256_bytes
from .envs import make_env
from .rng import stream
from .tasks import combo_extra_tasks, pair_train_tasks, training_tasks

CACHE = Path(os.environ.get("RDT_CACHE", ROOT / "rdt_cache"))
CONTEXT_SIZE = 20


def _atomic_savez(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def array_hash(*arrays) -> str:
    import hashlib
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- training data

@dataclass
class SeedData:
    """Training data of one seed. Rows are transitions; ``task`` indexes ``lams``."""
    seed: int
    q: np.ndarray
    v: np.ndarray
    u: np.ndarray
    y_raw: np.ndarray       # clean raw accelerations
    z: np.ndarray           # standard-normal noise draws, same shape as y_raw
    task: np.ndarray        # int task index per row
    lams: np.ndarray        # [T,k] descriptors
    block: np.ndarray       # block id per row (2 nominal blocks + one per task)
    n_base: int             # rows of the base (single-edit) design; extra rows follow
    meta: dict = field(default_factory=dict)

    def hash(self):
        return array_hash(self.q, self.v, self.u, self.y_raw, self.z, self.task, self.lams)


def _label(env, q, v, u, lams, task):
    y = np.empty((len(q), env.d))
    for t in np.unique(task):
        i = np.flatnonzero(task == t)
        y[i] = env.f(q[i], v[i], u[i], lams[t])
    return y


def build_seed_data(cfg: RunConfig, seed: int) -> SeedData:
    env = make_env(cfg.env)
    k, N = env.k, cfg.N
    levels = cfg.levels()
    base_tasks = training_tasks(k, levels)
    # block sizes: two nominal blocks, then one block per nonzero axis task
    if cfg.equal_label_budget:
        per_axis = int(round(N * len(plan()["train"]) / len(levels)))
    else:
        per_axis = N
    sizes = [N, N] + [per_axis] * (len(base_tasks) - 1)
    tasks_of_block = [0, 0] + list(range(1, len(base_tasks)))
    n_base = int(sum(sizes))
    q, v, u = env.sample(stream(seed, "train", "states"), n_base)
    task = np.concatenate([np.full(s, t) for s, t in zip(sizes, tasks_of_block)])
    block = np.concatenate([np.full(s, b) for b, s in enumerate(sizes)])
    lams = list(base_tasks)
    extra = []
    # E4: extra combination tasks at training levels, fixed extra budget
    if cfg.extra_combos:
        combos = combo_extra_tasks(k, cfg.extra_combos, seed, levels)
        n1 = cfg.extra_budget_mult * N // cfg.extra_combos
        extra.append(("e4", combos, n1))
    # E5: pair tasks (both factors of the pair edited)
    if cfg.pair_tasks:
        pairs = pair_train_tasks(env.params, tuple(cfg.pair), cfg.pair_tasks, seed, levels)
        extra.append(("e5", pairs, N))
    for name, tl, n1 in extra:
        qe, ve, ue = env.sample(stream(seed, "train", f"states-{name}", hash_obj([list(map(list, tl)), n1])), n1 * len(tl))
        te = np.concatenate([np.full(n1, len(lams) + i) for i in range(len(tl))])
        be = block.max() + 1 + te - len(lams)
        lams += list(tl)
        q, v, u = np.concatenate([q, qe]), np.concatenate([v, ve]), np.concatenate([u, ue])
        task, block = np.concatenate([task, te]), np.concatenate([block, be])
    lams = np.array(lams)
    y = _label(env, q, v, u, lams, task)
    z = stream(seed, "train", "noise").standard_normal(size=(n_base, env.d))
    if len(q) > n_base:
        z = np.concatenate([z, stream(seed, "train", "noise-extra", cfg.extra_combos, cfg.pair_tasks,
                                      str(cfg.pair)).standard_normal(size=(len(q) - n_base, env.d))])
    if not np.isfinite(y).all():
        raise FloatingPointError(f"nonfinite training labels {cfg.env} seed {seed}")
    return SeedData(seed, q, v, u, y, z, task, lams, block, n_base,
                    meta=dict(levels=list(levels), sizes=sizes, env=env.record()))


def load_seed_data(cfg: RunConfig, seed: int, cache=True) -> SeedData:
    key = hash_obj([cfg.data_dict(), seed])
    path = CACHE / "train" / cfg.env / f"{key}_s{seed}.npz"
    if cache and path.exists():
        a = np.load(path, allow_pickle=False)
        return SeedData(seed, a["q"], a["v"], a["u"], a["y_raw"], a["z"], a["task"], a["lams"], a["block"],
                        int(a["n_base"]), meta=json.loads(str(a["meta"])))
    sd = build_seed_data(cfg, seed)
    if cache:
        _atomic_savez(path, q=sd.q, v=sd.v, u=sd.u, y_raw=sd.y_raw, z=sd.z, task=sd.task, lams=sd.lams,
                      block=sd.block, n_base=sd.n_base, meta=json.dumps(sd.meta))
    return sd


# --------------------------------------------------------------------------- scales

@dataclass
class Scales:
    """Training-only scales, shared by every method of a (system, seed, data design)."""
    S: np.ndarray    # [d] output scale
    mx: np.ndarray   # feature mean/std of (q,v) features
    sx: np.ndarray
    mq: np.ndarray   # feature mean/std of configuration features (velocity zeroed)
    sq: np.ndarray

    @staticmethod
    def fit(env, sd: SeedData, N: int) -> "Scales":
        base = slice(0, sd.n_base)  # extra E4/E5 rows never change the scales
        S = sd.y_raw[:N].std(0) + 1e-6
        X = env.feats(sd.q[base], sd.v[base])
        XQ = env.feats(sd.q[base], 0 * sd.v[base])
        return Scales(S, X.mean(0), X.std(0) + 1e-3, XQ.mean(0), XQ.std(0) + 1e-3)

    def x(self, env, q, v):
        return ((env.feats(q, v) - self.mx) / self.sx).astype(np.float32)

    def xq(self, env, q):
        return ((env.feats(q, np.zeros(q.shape[:-1] + (env.nv,))) - self.mq) / self.sq).astype(np.float32)

    def y(self, y_raw):
        return y_raw / self.S

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("S", "mx", "sx", "mq", "sq")}

    def hash(self):
        return array_hash(self.S, self.mx, self.sx, self.mq, self.sq)


@dataclass
class TrainTensors:
    """Normalized training arrays of one seed, ready for a model."""
    x: np.ndarray
    xq: np.ndarray
    u: np.ndarray
    y: np.ndarray      # noisy normalized labels
    lam: np.ndarray    # [rows,k] descriptor per row
    task: np.ndarray
    lams: np.ndarray


def train_tensors(cfg: RunConfig, sd: SeedData, sc: Scales) -> TrainTensors:
    env = make_env(cfg.env)
    y = sc.y(sd.y_raw) + cfg.noise_sd * sd.z
    return TrainTensors(sc.x(env, sd.q, sd.v), sc.xq(env, sd.q), sd.u.astype(np.float32), y.astype(np.float32),
                        sd.lams[sd.task].astype(np.float32), sd.task, sd.lams)


# --------------------------------------------------------------------------- panels

@dataclass
class Panel:
    """Query panel of one (system, seed, split): one common 500-input reference set for
    every task, clean labels, and a fixed 20-transition noisy context per task."""
    env: str
    seed: int
    split: str
    tasks: list
    q: np.ndarray
    v: np.ndarray
    u: np.ndarray
    y_raw: np.ndarray        # [T,500,d] clean target labels
    f0_raw: np.ndarray       # [500,d] nominal (privileged diagnostics only)
    singles_raw: np.ndarray  # [T,k,500,d] single-edit outputs at target levels (privileged)
    cq: np.ndarray           # [T,20,nq] context inputs
    cv: np.ndarray
    cu: np.ndarray
    cy_raw: np.ndarray       # [T,20,d] clean context labels
    cz: np.ndarray           # [T,20,d] standard-normal noise
    valid: np.ndarray        # [T] simulation panel validity (identical for all methods)

    def hash(self):
        return array_hash(self.q, self.v, self.u, self.y_raw, self.cq, self.cv, self.cu, self.cy_raw, self.cz,
                          np.array([t["lam"] for t in self.tasks]))

    @property
    def lams(self):
        return np.array([t["lam"] for t in self.tasks], dtype=np.float64)


def build_panel(env_name: str, seed: int, split: str, tasks: list, n_query: int | None = None,
                purpose: str | None = None, singles: bool = True) -> Panel:
    env = make_env(env_name)
    n_query = n_query or plan()["queries_per_task"]
    qs = plan()["query_stream"].get(split, split) if purpose is None else purpose
    q, v, u = env.sample(stream(seed, "panel", "query", qs), n_query)
    T, k, d = len(tasks), env.k, env.d
    y = np.empty((T, n_query, d))
    f0 = env.f(q, v, u, np.zeros(k))
    sing = np.zeros((T, k, n_query, d)) if singles else np.zeros((T, 0, n_query, d))
    cq = np.empty((T, CONTEXT_SIZE, env.nq))
    cv = np.empty((T, CONTEXT_SIZE, env.nv))
    cu = np.empty((T, CONTEXT_SIZE, env.nu))
    cy = np.empty((T, CONTEXT_SIZE, d))
    cz = np.empty((T, CONTEXT_SIZE, d))
    single_cache = {}
    for i, t in enumerate(tasks):
        lam = np.asarray(t["lam"], float)
        y[i] = env.f(q, v, u, lam)
        if singles:
            for j in range(k):
                if lam[j] != 0:
                    key = (j, float(lam[j]))
                    if key not in single_cache:
                        e = np.zeros(k)
                        e[j] = lam[j]
                        single_cache[key] = env.f(q, v, u, e)
                    sing[i, j] = single_cache[key]
                else:
                    sing[i, j] = f0
        a, b, c = env.sample(stream(seed, "context", "states", qs, t["task_id"]), CONTEXT_SIZE)
        cq[i], cv[i], cu[i] = a, b, c
        cy[i] = env.f(a, b, c, lam)
        cz[i] = stream(seed, "context", "noise", qs, t["task_id"]).standard_normal(size=(CONTEXT_SIZE, d))
    valid = np.isfinite(y).all((1, 2)) & np.isfinite(cy).all((1, 2)) & (np.abs(y).max((1, 2)) < 1e8)
    return Panel(env_name, seed, split, list(tasks), q, v, u, y, f0, sing, cq, cv, cu, cy, cz, valid)


def load_panel(env_name: str, seed: int, split: str, tasks: list, cache=True, **kw) -> Panel:
    key = hash_obj([env_name, seed, split, [(t["task_id"], t["lam"]) for t in tasks], kw, make_env(env_name).record()])
    path = CACHE / "panels" / env_name / f"{split}_{key}_s{seed}.npz"
    if cache and path.exists():
        a = np.load(path, allow_pickle=False)
        return Panel(env_name, seed, split, json.loads(str(a["tasks"])), a["q"], a["v"], a["u"], a["y_raw"],
                     a["f0_raw"], a["singles_raw"], a["cq"], a["cv"], a["cu"], a["cy_raw"], a["cz"], a["valid"])
    p = build_panel(env_name, seed, split, tasks, **kw)
    if cache:
        _atomic_savez(path, tasks=json.dumps(p.tasks), q=p.q, v=p.v, u=p.u, y_raw=p.y_raw, f0_raw=p.f0_raw,
                      singles_raw=p.singles_raw, cq=p.cq, cv=p.cv, cu=p.cu, cy_raw=p.cy_raw, cz=p.cz, valid=p.valid)
    return p


def assert_disjoint(panel: Panel):
    """Context and query inputs must be disjoint."""
    qset = {r.tobytes() for r in np.concatenate([panel.q, panel.v, panel.u], 1)}
    ctx = np.concatenate([panel.cq, panel.cv, panel.cu], -1).reshape(-1, panel.q.shape[1] + panel.v.shape[1] + panel.u.shape[1])
    bad = sum(r.tobytes() in qset for r in ctx)
    if bad:
        raise AssertionError(f"{bad} context transitions coincide with query inputs")


# --------------------------------------------------------------------------- paired track

def paired_data(cfg: RunConfig, seed: int):
    """Matched track (PROTOCOL baseline budgets 2): N shared input tuples labelled at every
    source task, plus a separate block of N reference tuples. Noisy anchors."""
    env = make_env(cfg.env)
    tl = np.array(training_tasks(env.k, cfg.levels()))
    q, v, u = env.sample(stream(seed, "paired", "states"), cfg.N)
    y = np.stack([env.f(q, v, u, lam) for lam in tl])
    z = stream(seed, "paired", "noise").standard_normal(size=y.shape)
    return dict(q=q, v=v, u=u, y_raw=y, z=z, lams=tl)


def data_record(cfg: RunConfig, sds, scales) -> dict:
    return dict(config=cfg.to_dict(), data_hashes={sd.seed: sd.hash() for sd in sds},
                scale_hashes={sd.seed: s.hash() for sd, s in zip(sds, scales)},
                env=make_env(cfg.env).record(), plan_sha256=sha256_bytes((ROOT / "rdt_spec/spec/plan.json").read_bytes()))
