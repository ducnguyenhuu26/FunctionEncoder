"""DEV export, two-stage gate, freeze, and the test lock.

Test metrics stay closed until selection is frozen: ``require_frozen`` is called by every
code path that evaluates the test split and refuses unless freeze.json exists and the
plan, manifest and code revision match it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

from .config import MAIN_SYSTEMS, ROOT, manifest_hash, plan, plan_hash, sha256_file
from .tasks import _protocol

DEV_FIELDS = ["split", "env", "seed", "method", "task_id", "mode", "status", "n_query", "rmse"]


def code_revision() -> dict:
    h = hashlib.sha256()
    for p in sorted((ROOT / "rdt").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())             # same hash on Windows and Linux
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    rev = dict(code_sha256=h.hexdigest())
    try:
        rev["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                         check=True).stdout.strip()
        rev["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "rdt"], cwd=ROOT, capture_output=True,
                                               text=True).stdout.strip())
    except Exception:  # noqa: BLE001  (git optional on Kaggle)
        rev["git_head"] = None
    return rev


def read_records(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def export_dev(record_paths, out: Path) -> int:
    """Write DEV.csv: the three heads, zero-shot, dev split, main systems. Failed or
    missing cells are written as they are (the gate rejects them, they stay visible)."""
    heads = set(plan()["heads"])
    rows = [r for r in read_records(record_paths)
            if r["split"] == "dev" and r["method"] in heads and r["mode"] == "zero" and int(r["n_ctx"]) == 0
            and r["env"] in MAIN_SYSTEMS and r["track"] == "primary"]
    seen = set()
    out = Path(out)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DEV_FIELDS)
        w.writeheader()
        for r in rows:
            key = (r["env"], r["seed"], r["method"], r["task_id"])
            if key in seen:
                raise ValueError(f"duplicate DEV cell {key}")
            seen.add(key)
            w.writerow(dict(split="dev", env=r["env"], seed=int(r["seed"]), method=r["method"], task_id=r["task_id"],
                            mode="zero", status=r["status"], n_query=int(r["n_query"]),
                            rmse=r["rmse"]))
    return len(rows)


def gate(dev_csv: Path) -> dict:
    with open(dev_csv) as f:
        result = _protocol().decide(csv.DictReader(f))
    result["dev_sha256"] = sha256_file(dev_csv)
    return result


def freeze(selection: dict, dev_csv: Path, fit_hashes: dict, data_hashes: dict, out: Path) -> dict:
    rec = dict(selection=selection, selected=selection["selected"], plan_sha256=plan_hash(),
               manifest_sha256=manifest_hash(), dev_sha256=sha256_file(dev_csv), code=code_revision(),
               fit_hashes=fit_hashes, data_hashes=data_hashes, plan_version=plan()["version"])
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: a freeze is never overwritten. Version a new protocol instead.")
    out.write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def require_frozen(freeze_path: Path, allow_code_change=False) -> dict:
    p = Path(freeze_path)
    if not p.exists():
        raise PermissionError("test metrics are closed: run the gate and `python -m rdt freeze` first")
    rec = json.loads(p.read_text())
    if rec["plan_sha256"] != plan_hash() or rec["manifest_sha256"] != manifest_hash():
        raise PermissionError("plan or manifest changed after freeze")
    if rec["code"]["code_sha256"] != code_revision()["code_sha256"] and not allow_code_change:
        raise PermissionError("code changed after freeze; rerun affected comparisons or pass --allow-code-change "
                              "(recorded in the outputs)")
    return rec
