"""Versioned configuration. The plan (rdt_spec/spec/plan.json) is the single source of
truth for factor order, levels, seeds, strata and budgets. Run configurations are
plain dataclasses whose canonical JSON hash identifies every artefact they produce.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "rdt_spec"
PLAN_PATH = SPEC / "spec" / "plan.json"
MANIFEST_PATH = SPEC / "spec" / "main_new.csv"

MAIN_SYSTEMS = ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7")
BOUNDARY_SYSTEMS = ("Swimmer", "Circuit", "Quad3D", "ArmPayload")
APPENDIX_SYSTEMS = ("Reacher_free", "IDP_free", "CartPole", "PowerGrid")
MASS_FACTORS = ("mass_only", "root_mass", "limb_mass")  # inertia_only is NOT a mass edit


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def hash_obj(obj, n=16) -> str:
    return sha256_bytes(canonical_json(obj).encode())[:n]


@lru_cache(maxsize=1)
def plan() -> dict:
    return json.loads(PLAN_PATH.read_text())


def plan_hash() -> str:
    return sha256_file(PLAN_PATH)


def manifest_hash() -> str:
    return sha256_file(MANIFEST_PATH)


def factor_order(env: str) -> list[str]:
    """Declared factor order. Main systems come from plan.json; the others are the
    archived simulator order, asserted against the simulator when the env is built."""
    fo = plan()["factor_order"]
    if env in fo:
        return list(fo[env])
    from .envs import make_env  # local import: envs imports mujoco lazily
    return list(make_env(env).params)


@dataclass
class RunConfig:
    """Everything that changes a fitted model. Changing any field changes the hash and
    therefore the output directory, so stale results can never be reused silently."""
    env: str
    seeds: tuple = tuple(plan()["seeds"])
    N: int = plan()["base_run"]["N"]
    width: int = plan()["base_run"]["width"]
    steps: int = plan()["base_run"]["steps"]
    batch: int = plan()["base_run"]["batch"]
    width_A: int = plan()["width_A"]
    lr: float = 2e-3
    weight_decay: float = 1e-5
    pct_start: float = 0.05
    huber_delta: float = plan()["huber_delta"]
    reg_weight: float = plan()["reg_weight"]
    noise_sd: float = plan()["noise_sd"]
    relative_floor: float = plan()["relative_floor"]
    train_levels: tuple = tuple(plan()["train"])
    # experiment variants (all default to the primary estimand)
    level_set: tuple | None = None        # E3: override training levels per factor
    equal_label_budget: bool = False      # E3: keep total axis labels at 4N per factor
    extra_combos: int = 0                 # E4: number M of extra combination tasks
    extra_budget_mult: int = 4            # E4: extra labels = mult * N
    pair_tasks: int = 0                   # E5: number r of pair tasks
    pair: tuple | None = None             # E5: factor names of the repaired pair
    tag: str = "main"
    version: str = plan()["version"]

    @staticmethod
    def for_env(env: str, **over) -> "RunConfig":
        base = {}
        if env == "Arm7":
            r = plan()["Arm7_run"]
            base = dict(N=r["N"], width=r["width"], steps=r["steps"], batch=r["batch"])
        base.update(over)
        if "seeds" in base:
            base["seeds"] = tuple(int(s) for s in base["seeds"])
        return RunConfig(env=env, **base)

    @staticmethod
    def smoke(env: str, **over) -> "RunConfig":
        base = dict(N=192, width=64, steps=60, batch=128, tag="smoke")
        base.update(over)
        return RunConfig.for_env(env, **base)

    def levels(self) -> tuple:
        return tuple(self.level_set) if self.level_set is not None else tuple(self.train_levels)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def data_dict(self) -> dict:
        """Fields that determine the training data (independent of seeds and of the
        optimiser), used to key cached datasets per seed."""
        d = self.to_dict()
        for key in ("seeds", "width", "steps", "batch", "width_A", "lr", "weight_decay",
                    "pct_start", "huber_delta", "reg_weight", "relative_floor", "tag"):
            d.pop(key)
        return d

    def hash(self) -> str:
        return hash_obj(self.to_dict())

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        d = dict(d)
        for key in ("seeds", "train_levels", "level_set", "pair"):
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        return RunConfig(**d)


@dataclass
class TrainOptions:
    """Execution details that must not change results (beyond GEMM tolerance)."""
    device: str = "auto"
    threads: int = 1
    checkpoint_every: int = 1000
    log_every: int = 500
    seed_chunk: int = 0  # 0: all seeds in one batched model; >0 split for memory (same updates)
    extra: dict = field(default_factory=dict)
