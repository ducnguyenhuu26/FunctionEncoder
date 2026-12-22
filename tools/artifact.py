"""Collect the raw results of the paper into artifact/, or verify that folder.

    python tools/artifact.py pack DRIVE OUT [--tag main]   read DRIVE/runs/<tag> and DRIVE/table1_*/runs/<tag>
    python tools/artifact.py verify artifact               recompute every checksum

Nothing under DRIVE is changed. OUT must not exist. Layout of OUT:
    main/, extension/        one folder per frozen plan (four systems, three systems)
        records/<exp>/       raw per-task records, one gzip CSV per system
        fits.jsonl.gz        fit.json and config.json of every fit, one line per fit
        logs.zip             training and evaluation logs
        (other files)        freeze, selection, development data, tuning, reports, failures
    noise_rules/             composition rules under imprecise descriptors
    checkpoints.csv          path and size of every weight file (not included)
    MANIFEST.csv             file, bytes and sha256 of the uncompressed content, source path under DRIVE
The archive is also written as OUT.tar.000, OUT.tar.001, ... with OUT.tar.sha256.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PART = 9_000_000
WEIGHTS = (".pt", ".ckpt")
FIT = ("fit.json", "config.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def gz(b):
    return gzip.compress(b, 9, mtime=0)


def files(root):
    return sorted(p for p in root.rglob("*") if p.is_file())


def read_all(paths):
    with ThreadPoolExecutor(16) as ex:
        return zip(paths, ex.map(Path.read_bytes, paths))


def pack(drive, out, tag):
    if out.exists():
        sys.exit(f"{out} exists")
    ext = [p for p in sorted(drive.glob("table1_*")) if (p / "runs" / tag).is_dir()]
    if len(ext) > 1:
        sys.exit(f"more than one extension run: {[p.name for p in ext]}")
    roots = [("main", drive / "runs" / tag)] + [("extension", p / "runs" / tag) for p in ext]
    out.mkdir(parents=True)
    man, ckpt = [], []

    def put(rel, data, src):
        """Write one file; large text is gzipped. The checksum is that of the uncompressed content."""
        pack_it = rel.endswith((".csv", ".jsonl")) and len(data) > 20_000
        dst = out / (rel + ".gz" if pack_it else rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(gz(data) if pack_it else data)
        man.append((dst.relative_to(out).as_posix(), len(data), sha(data), src))

    for name, root in roots:
        every, logs, fits = files(root), [], {}
        ckpt += [(p.relative_to(drive).as_posix(), p.stat().st_size) for p in every if p.suffix in WEIGHTS]
        for p, data in read_all([p for p in every if p.suffix not in WEIGHTS]):
            rel, src = p.relative_to(root).as_posix(), p.relative_to(drive).as_posix()
            if p.name in FIT:
                fits.setdefault(p.parent.relative_to(root).as_posix(), {})[p.stem] = json.loads(data)
            elif p.suffix == ".log":
                logs.append((rel, data))
            else:
                put(f"{name}/{rel}", data, src)
        rows = "".join(json.dumps({"dir": d, **v}, sort_keys=True) + "\n" for d, v in sorted(fits.items()))
        put(f"{name}/fits.jsonl", rows.encode(), f"{len(fits)} fit directories")
        if logs:
            with zipfile.ZipFile(out / name / "logs.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for rel, data in logs:
                    z.writestr(zipfile.ZipInfo(rel), data, zipfile.ZIP_DEFLATED)
            data = (out / name / "logs.zip").read_bytes()
            man.append((f"{name}/logs.zip", len(data), sha(data), f"{len(logs)} log files"))
        print(name, len(every), "files,", len(fits), "fits,", len(logs), "logs", flush=True)
    for rel in ("noise_rules", "runs/parity.json"):
        p = drive / rel
        for q, data in read_all(files(p) if p.is_dir() else [p] if p.exists() else []):
            put(q.relative_to(drive).as_posix().replace("runs/", "main/"), data, q.relative_to(drive).as_posix())
    write_csv(out / "checkpoints.csv", ("path", "bytes"), ckpt)
    write_manifest(out, man)
    verify(out)

    tar = out.with_name(out.name + ".tar")
    with tarfile.open(tar, "w") as t:
        t.add(out, "artifact")
    sums = []
    with open(tar, "rb") as f:
        for i, b in enumerate(iter(lambda: f.read(PART), b"")):
            part = Path(f"{tar}.{i:03d}")
            part.write_bytes(b)
            sums.append(f"{sha(b)}  {part.name}\n")
    tar.unlink()
    Path(f"{tar}.sha256").write_text("".join(sums), newline="\n")
    print(len(man), "files,", len(ckpt), "weight files listed,", len(sums), "parts")


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def write_manifest(out, rows):
    write_csv(out / "MANIFEST.csv", ("path", "bytes", "sha256", "source"), sorted(rows))


def verify(out):
    with open(out / "MANIFEST.csv", newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    bad = []
    for r in rows:
        p = out / r["path"]
        data = p.read_bytes() if p.exists() else b""
        if r["path"].endswith(".gz"):
            data = gzip.decompress(data) if data else data
        if len(data) != int(r["bytes"]) or sha(data) != r["sha256"]:
            bad.append(r["path"])
    listed = {r["path"] for r in rows} | {"MANIFEST.csv", "checkpoints.csv", "README.md"}
    extra = [p.relative_to(out).as_posix() for p in files(out) if p.relative_to(out).as_posix() not in listed]
    print(f"{len(rows) - len(bad)} of {len(rows)} files verified; unlisted: {extra or 'none'}")
    if bad or extra:
        sys.exit(f"bad: {bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("drive", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--tag", default="main")
    sub.add_parser("verify").add_argument("out", type=Path)
    x = ap.parse_args()
    pack(x.drive, x.out, x.tag) if x.cmd == "pack" else verify(x.out)
