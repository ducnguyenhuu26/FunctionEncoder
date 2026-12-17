"""Seed-batched building blocks.

Every parameter has a leading seed axis E. Seed e is initialised from its own keyed CPU
generator (seed, 'init', component, shape), so a seed trained alone, inside a batch, or
in a reordered batch starts from identical weights, and compatible heads (same component
name and shape) share their numerator initialization.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..rng import torch_generator


class Lin(nn.Module):
    """Batched affine layer y = x W + b with the legacy uniform(+-1/sqrt(i)) init; the final
    layer weight is multiplied by ``scale`` and its bias too when scale < 1."""

    def __init__(self, E: int, i: int, n: int, scale: float = 1.0):
        super().__init__()
        self.i, self.n, self.scale = i, n, scale
        self.W = nn.Parameter(torch.empty(E, i, n))
        self.b = nn.Parameter(torch.empty(E, 1, n))

    @torch.no_grad()
    def init_(self, seeds, component: str):
        c = 1 / self.i ** .5
        for e, s in enumerate(seeds):
            g = torch_generator(s, "init", component, self.i, self.n)
            W = torch.empty(self.i, self.n).uniform_(-c, c, generator=g) * self.scale
            b = torch.empty(1, self.n).uniform_(-c, c, generator=g) * (self.scale if self.scale < 1 else 1.)
            self.W[e].copy_(W)
            self.b[e].copy_(b)

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.W)


class MLP(nn.Module):
    """Lin, act, h x (Lin, act), Lin(scale). hidden=2 gives three hidden layers."""

    def __init__(self, E, i, hidden, width, n, scale=1.0, act=nn.SiLU):
        super().__init__()
        layers = [Lin(E, i, width), act()]
        for _ in range(hidden):
            layers += [Lin(E, width, width), act()]
        layers += [Lin(E, width, n, scale)]
        self.net = nn.Sequential(*layers)

    def init_(self, seeds, component):
        for li, layer in enumerate(l for l in self.net if isinstance(l, Lin)):
            layer.init_(seeds, f"{component}/{li}")

    def forward(self, x):
        E = self.net[0].W.shape[0]
        shape = x.shape
        y = self.net(x.reshape(E, -1, shape[-1]))
        return y.reshape(*shape[:-1], y.shape[-1])


class SeqMLP(nn.Module):
    """Release-style MLP (TaskExtrapolation ``mlp``): Lin/act between layers, no final act."""

    def __init__(self, E, sizes, act=nn.ReLU, scale=1.0):
        super().__init__()
        layers = []
        for a in range(len(sizes) - 1):
            layers.append(Lin(E, sizes[a], sizes[a + 1], scale if a == len(sizes) - 2 else 1.0))
            if a < len(sizes) - 2:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def init_(self, seeds, component):
        for li, layer in enumerate(l for l in self.net if isinstance(l, Lin)):
            layer.init_(seeds, f"{component}/{li}")

    def forward(self, x):
        E = self.net[0].W.shape[0]
        shape = x.shape
        y = self.net(x.reshape(E, -1, shape[-1]))
        return y.reshape(*shape[:-1], y.shape[-1])


def contract_affine(B, u, nb, d, m):
    """B [E,...,nb*d*(1+m)] -> h [E,...,nb,d] = B0 + B1 u (affine in the control)."""
    B = B.view(*B.shape[:-1], nb, d, 1 + m)
    return B[..., 0] + torch.einsum("...jdm,...m->...jd", B[..., 1:], u)


def n_params(module: nn.Module, per_seed=True) -> int:
    total = sum(p.numel() for p in module.parameters())
    if per_seed:
        E = next(iter(module.parameters())).shape[0]
        return total // E
    return total


def param_order(module: nn.Module) -> list:
    return [(n, tuple(p.shape[1:])) for n, p in module.named_parameters()]


def check_param_order(module: nn.Module, expected: list):
    got = [(n, tuple(s)) for n, s in param_order(module)]
    exp = [(n, tuple(s)) for n, s in expected]
    if got != exp:
        raise RuntimeError(f"model parameter order changed:\n got {got}\n expected {exp}")


def match_width(build, target: int, lo=8, hi=4096) -> int:
    """Smallest width whose per-seed parameter count is closest to target."""
    best, bw = None, lo
    while lo <= hi:
        mid = (lo + hi) // 2
        n = build(mid)
        if best is None or abs(n - target) < best:
            best, bw = abs(n - target), mid
        if n < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return bw
