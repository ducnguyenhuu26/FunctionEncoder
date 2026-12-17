"""Shared plumbing for experiment drivers: run roots, open/closed splits, record files."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from ..config import MAIN_SYSTEMS, RunConfig, TrainOptions, plan
from ..envs import make_env
from ..evaluate import FIELDS, DIAG_FIELDS, Recorder
from ..pipeline import RUNS, SystemRun
from ..protocol import require_frozen

OPEN_SPLITS = ("dev", "axis")  # everything else is closed until selection is frozen


class Ctx:
    """Execution context of one CLI invocation."""

    def __init__(self, root=RUNS, smoke=False, seeds=None, opts: TrainOptions | None = None, allow_code_change=False,
                 log=print, overrides=None):
        self.root, self.smoke, self.seeds = Path(root), smoke, seeds
        self.opts = opts or TrainOptions()
        self.allow_code_change, self.log = allow_code_change, log
        self.overrides = overrides or {}
        self._runs = {}

    def config(self, env: str, tag: str = "main", **over) -> RunConfig:
        over = dict(self.overrides, **over)
        if self.seeds:
            over["seeds"] = tuple(self.seeds)
        if self.smoke:
            return RunConfig.smoke(env, tag=f"smoke-{tag}" if tag != "main" else "smoke", **over)
        return RunConfig.for_env(env, tag=tag, **over)

    def run(self, cfg: RunConfig) -> SystemRun:
        h = cfg.hash()
        if h not in self._runs:
            self._runs[h] = SystemRun(cfg, root=self.root, opts=self.opts, log=self.log)
        return self._runs[h]

    @property
    def tag_root(self) -> Path:
        return self.root / ("smoke" if self.smoke else "main")

    @property
    def freeze_path(self) -> Path:
        return self.tag_root / "freeze.json"

    def selection(self) -> dict:
        return json.loads(self.freeze_path.read_text())

    def selected(self) -> str:
        return self.selection()["selected"]

    def guard(self, split: str):
        """Closed splits need a valid freeze."""
        if split in OPEN_SPLITS:
            return None
        return require_frozen(self.freeze_path, self.allow_code_change)

    def records(self, exp: str, env: str, part: str = "") -> Path:
        return self.tag_root / "records" / exp / f"{env}{('_' + part) if part else ''}.csv"


def write_records(rec: Recorder, path: Path, meta: dict | None = None):
    """Atomic (re)write of one deterministic record file and its diagnostics; never deletes
    anything else."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for rows, fields, p in ((rec.rows, FIELDS, path), (rec.diags, DIAG_FIELDS, path.with_name(path.stem + "_diag.csv"))):
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, p)
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    return path


def envs_of(arg) -> list[str]:
    if arg in (None, "main", "all"):
        return list(MAIN_SYSTEMS)
    if arg == "boundary":
        return list(plan()["boundary"])
    out = [a for a in str(arg).split(",") if a]
    for e in out:
        make_env(e)
    return out


def group_a_methods(k: int) -> list[str]:
    return ["psd_v2", "psd_v1", "lft", "add_quad", "add_linear", "ctx", "ctx_spd", "ctx_host", "rte_adapt",
            f"camel_phi_r{k}", f"camel_phi_r{2 * k}"]
