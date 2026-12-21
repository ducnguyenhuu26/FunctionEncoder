"""Simulated systems. ``make_env(name)`` returns an object with a common interface:

    params           ordered factor names (asserted against plan.json for main systems)
    k, d, m, nq      factors, output (velocity) size, control size, configuration size
    dt               single integration step (frame skip 1 for MuJoCo)
    sample(r, n)     reference states (q, v, u) from short random-control rollouts
    feats(q, v)      legacy input features; feats(q, 0*v) feeds the metric network
    f(q, v, u, lam)  one-step acceleration (v+ - v)/dt of the edited system
    step(q, v, u, lam) -> (q+, v+)       exact one step (rollouts, control)
    integrate(q, v_next) -> q+           position update used by learned rollouts
    record()         integrator, step, flags and asset hashes
"""
from __future__ import annotations

from functools import lru_cache

from ..config import plan


@lru_cache(maxsize=None)
def make_env(name: str):
    from . import ext, marine, mujoco_sys
    if name in ext.FN:
        env = ext.Ext(name)
    elif name == "BlueROV2":
        env = marine.BlueROV2(name)
    else:
        env = mujoco_sys.MJ(name)
    declared = plan()["factor_order"].get(name)
    if declared is not None and list(env.params) != list(declared):
        raise ValueError(f"factor order of {name} {env.params} != plan.json {declared}")
    return env


ALL_SYSTEMS = ("Quad3D_fixg", "ArmPayload_fixg", "AUV", "Arm7", "Swimmer", "Circuit", "Quad3D",
               "ArmPayload", "Reacher_free", "IDP_free", "CartPole", "PowerGrid")
