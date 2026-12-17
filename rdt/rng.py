"""Keyed random streams.

Every random draw in the project comes from a stream keyed by immutable labels:
(run seed, role, purpose, optional extra labels). A stream never depends on the
order in which methods, systems or seeds are processed, on batch shapes, or on
which other streams were consumed before. This removes the archive's bugs where the
first seed and batched RNG order affected every fit, and where noise depended on
batch shape.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .config import plan


def key(*labels) -> int:
    """64-bit integer derived from the manifest RNG constant and the labels."""
    text = "|".join([str(plan()["manifest_rng"])] + [str(x) for x in labels])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def stream(seed: int, role: str, purpose: str, *extra) -> np.random.Generator:
    """Independent NumPy generator for (seed, role, purpose, *extra)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key(int(seed), role, purpose, *extra))))


def torch_generator(seed: int, role: str, purpose: str, *extra, device="cpu"):
    import torch
    g = torch.Generator(device=device)
    g.manual_seed(key(int(seed), role, purpose, *extra) & ((1 << 63) - 1))
    return g
