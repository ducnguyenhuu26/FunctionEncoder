"""MuJoCo systems, ported from archive/code/mujoco_envs.py and gpu_suite.py.

Differences from the archive, all required by METHOD.md / ACCEPTANCE.md:
* always a single integration step (frame skip 1), including in tracking;
* legacy asset bytes are vendored in ``assets/`` and their hashes checked at load;
* batched stepping uses ``mujoco.rollout`` with an explicit zero warm start, so the
  result of a sample never depends on which samples were simulated before it.
"""
from __future__ import annotations

import copy
import hashlib
import os
from collections import OrderedDict

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

# SHA256 of the legacy asset bytes. arm4/arm7/auv/quad3d/reacher_free are the archived
# custom models; the gymnasium models are vendored copies (gymnasium 1.3.0 package).
ASSET_SHA256 = {
    "arm4.xml": "d033957644ce842d0a0e921ea1e959fa023da5a9900a366fe52f889851e26ace",
    "arm7.xml": "aa7ac244d017cf0dfa1d1372e2c69bfca7b06d06ccd2019c3bd280cb4d004a18",
    "auv.xml": "0690ae18bef901e45f25353461a014a3859190c815d9b68d326b7118b097dbb6",
    "quad3d.xml": "80280929bff6ceef0b8009ec70ef6332cc8dbc8c788d8fd36c6a3def816a6b7e",
    "reacher_free.xml": "b6e9ec2cbf1201a26eb7694338a38c7fdae43d96f91255fce956307089de5283",
    "swimmer.xml": "25b0d46bf5522920fea6a579353aee39d391ad9e2a0574b53f83704c11b21b12",
    "inverted_double_pendulum.xml": "2b4eadf03bd79a8772abd4c1a626b5755747f841801a694ea9528cc49211ba46",
    "reacher.xml": "3fabc64fc738326485a8231a9a649f784090a0c3d8215f8d2ccd6038b8e60cc4",
    # new in review-4 (sources in the XML header)
    "panda7.xml": "c24471b8ccf6eb1bb340818aaa095bf8454acf7b68012e78389909cabbd44326",
    "trifinger.xml": "e0e005baf4ed7c130ee34b2fbd846d7f614aeb1fd46fbef828de6f4c91e57aa6",
    "crazyflie.xml": "0165377f8814691991da6dcdffb437cf1d0eaac7600de4874f126e9d4bf53da6",
    # appendix systems, verbatim copies from gymnasium 1.3.0 (MIT): envs/mujoco/assets
    "half_cheetah.xml": "11797a5d69e8ac955e89ca6fdd3a0087f1c990094fda401ac51420de1b6c5494",
    "hopper.xml": "3ce93a055ffdcd83c0c701d2400768e40d2cbb9532f3c4ae33377c27f8b39f9e",
    "walker2d_v5.xml": "6bed53a6cc3ca73c4fe8ac3486d3b4228927264a6454f4ef16d3eed3c58bc09d",
    "pusher_v5.xml": "3c9a717f6d2cecd555ab9b78694dba71019fa233230c68c8197ebb07d6713879",
}

# name -> (xml, root body, factors). Same table as the archive (frame skip dropped).
SPEC = {
    "InvertedDoublePendulum": ("inverted_double_pendulum.xml", "cart", ["root_mass", "limb_mass", "gear", "damping", "gravity"]),
    "ArmPayload": ("arm4.xml", "payload", ["root_mass", "limb_mass", "gear", "damping", "gravity"]),
    "Quad3D": ("quad3d.xml", "hull", ["mass_only", "inertia_only", "gear", "gravity", "density"]),
    "Reacher": ("reacher.xml", None, ["limb_mass", "gear", "damping", "armature"]),
    "Swimmer": ("swimmer.xml", "torso", ["root_mass", "limb_mass", "gear", "viscosity"]),
    "Arm7": ("arm7.xml", "payload", ["root_mass", "limb_mass", "gear", "damping", "armature"]),
    "AUV": ("auv.xml", "hull", ["mass_only", "inertia_only", "gear", "density", "viscosity"]),
    "Panda7": ("panda7.xml", "payload", ["root_mass", "limb_mass", "gear", "damping"]),
    "TriFinger": ("trifinger.xml", "payload", ["root_mass", "limb_mass", "gear", "damping"]),
    "Crazyflie": ("crazyflie.xml", "hull", ["mass_only", "inertia_only", "gear", "density"]),
}
# Appendix systems (gymnasium models). The plain names keep ground contact: a boundary case
# outside the joint law. The _free names disable constraints (no contact, no joint limits).
SPEC["HalfCheetah"] = ("half_cheetah.xml", "torso", ["root_mass", "limb_mass", "gear", "damping", "armature"])
SPEC["Hopper"] = ("hopper.xml", "torso", ["root_mass", "limb_mass", "gear", "damping", "armature"])
SPEC["Walker2d"] = ("walker2d_v5.xml", "torso", ["root_mass", "limb_mass", "gear", "damping", "armature"])
SPEC["Pusher"] = ("pusher_v5.xml", None, ["limb_mass", "gear", "damping", "armature"])
for _n in ("HalfCheetah", "Hopper", "Walker2d", "Pusher"):
    SPEC[_n + "_free"] = SPEC[_n]
for _n in ("Quad3D", "ArmPayload"):
    SPEC[_n + "_fixg"] = SPEC[_n][:2] + ([a for a in SPEC[_n][2] if a != "gravity"],)
SPEC["Reacher_free"] = ("reacher_free.xml", None, ["limb_mass", "gear", "damping", "armature"])
SPEC["IDP_free"] = ("inverted_double_pendulum.xml", "cart", ["root_mass", "limb_mass", "gear", "damping"])

STATE_FOOTPRINT = 4096  # LRU size of edited models


class MJ:
    is_mujoco = True

    def __init__(self, name: str):
        import mujoco
        self._mj = mujoco
        if name not in SPEC:
            raise KeyError(f"unknown system {name}")
        xml, self.root, params = SPEC[name]
        self.name, self.base = name, name.split("_")[0]
        self.params = list(params)
        path = os.path.join(HERE, xml)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if digest != ASSET_SHA256[xml]:
            raise RuntimeError(f"asset bytes changed: {xml} {digest}")
        self.asset = (xml, digest)
        self.m0 = mujoco.MjModel.from_xml_path(path)
        self.free = name.endswith("_free")
        if self.free:
            self.m0.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.nq, self.nv, self.nu = self.m0.nq, self.m0.nv, self.m0.nu
        self.k, self.d, self.m = len(self.params), self.nv, self.nu
        self.dt = float(self.m0.opt.timestep)
        self.cr = self.m0.actuator_ctrlrange.copy()
        self._cache: OrderedDict = OrderedDict()
        self._layout()
        self.threads = int(os.environ.get("RDT_SIM_THREADS", "1"))
        self._pool = None

    # ------------------------------------------------------------------ models
    def model(self, mult):
        """Edited model for multipliers 1+lam (factor order = self.params)."""
        mj = self._mj
        mult = np.asarray(mult, float)
        key = tuple(np.round(mult, 9))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        m = copy.deepcopy(self.m0)
        r = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, self.root) if self.root else -1
        for a, v in zip(self.params, mult):
            if a == "root_mass":
                m.body_mass[r] *= v
                m.body_inertia[r] *= v
            elif a == "mass_only":
                m.body_mass[r] *= v
            elif a == "inertia_only":
                m.body_inertia[r] *= v
            elif a == "density":
                m.opt.density *= v
            elif a == "limb_mass":
                q = np.array([i for i in range(1, m.nbody) if i != r])
                m.body_mass[q] *= v
                m.body_inertia[q] *= v
            elif a == "gear":
                m.actuator_gear[:] *= v
            elif a == "damping":
                m.dof_damping[:] *= v
            elif a == "armature":
                m.dof_armature[:] *= v
            elif a == "gravity":
                m.opt.gravity[:] *= v
            elif a == "friction":
                m.geom_friction[:] *= v
            elif a == "viscosity":
                m.opt.viscosity *= v
            else:
                raise KeyError(a)
        mj.mj_setConst(m, mj.MjData(m))
        self._cache[key] = m
        if len(self._cache) > STATE_FOOTPRINT:
            self._cache.popitem(last=False)
        return m

    # ------------------------------------------------------------------ stepping
    def _layout(self):
        mj = self._mj
        d = mj.MjData(self.m0)
        self._spec = mj.mjtState.mjSTATE_FULLPHYSICS
        self.nstate = mj.mj_stateSize(self.m0, self._spec)
        d.qpos[:] = 1e3 + np.arange(self.nq)
        d.qvel[:] = 2e3 + np.arange(self.nv)
        d.time = 0.0
        s = np.empty(self.nstate)
        mj.mj_getState(self.m0, d, s, self._spec)
        self._iq = np.array([int(np.flatnonzero(s == 1e3 + i)[0]) for i in range(self.nq)])
        self._iv = np.array([int(np.flatnonzero(s == 2e3 + i)[0]) for i in range(self.nv)])

    def _pool_data(self):
        if self._pool is None:
            self._pool = [self._mj.MjData(self.m0) for _ in range(max(1, self.threads))]
        return self._pool

    def roll(self, models, Q, V, U):
        """U [B,H,m]. Returns q [B,H,nq], v [B,H,nv] after each step."""
        from mujoco import rollout
        B, H = U.shape[:2]
        s0 = np.zeros((B, self.nstate))
        s0[:, self._iq] = Q
        s0[:, self._iv] = V
        st, _ = rollout.rollout(models, self._pool_data(), s0, np.ascontiguousarray(U, dtype=float),
                                initial_warmstart=np.zeros((B, self.nv)))
        return st[..., self._iq], st[..., self._iv]

    def step(self, Q, V, U, lam):
        models = self.model(1 + np.asarray(lam, float))
        q, v = self.roll(models, Q, V, np.asarray(U, float)[:, None])
        return q[:, 0], v[:, 0]

    def step_models(self, models, Q, V, U):
        q, v = self.roll(list(models), Q, V, np.asarray(U, float)[:, None])
        return q[:, 0], v[:, 0]

    def f(self, Q, V, U, lam):
        if len(Q) == 0:
            return np.zeros((0, self.nv))
        _, v1 = self.step(Q, V, U, lam)
        return (v1 - V) / self.dt

    def integrate(self, Q, Vn):
        """q+ from q and the next velocity (MuJoCo Euler/implicitfast position update)."""
        mj = self._mj
        out = np.array(Q, float, copy=True)
        for i in range(len(out)):
            mj.mj_integratePos(self.m0, out[i], np.ascontiguousarray(Vn[i], float), self.dt)
        return out

    # ------------------------------------------------------------------ data
    def sample(self, r: np.random.Generator, n: int):
        """States visited by short random-control rollouts of the reference system.
        Verbatim port of gpu_suite.sample (frame skip 1)."""
        base, d, m, nq = self.base, self.nv, self.nu, self.nq
        H = 10 if base in ("Quad3D", "AUV", "ArmPayload", "Arm7", "Panda7", "TriFinger", "Crazyflie") or self.free else 40
        B = int(np.ceil(n * 2 / H)) + 8
        Q = np.repeat(self.m0.qpos0[None], B, 0)
        V = np.zeros((B, d))
        if base in ("Quad3D", "AUV", "Crazyflie"):
            q = r.normal(size=(B, 4)) * [1, .35, .35, .5] + [1, 0, 0, 0]
            Q[:, 3:7] = q / np.linalg.norm(q, axis=1, keepdims=True)
            V = r.normal(size=(B, 6)) * [2, 2, 2, 1.5, 1.5, 1.]
        elif base in ("ArmPayload", "Arm7", "Panda7", "TriFinger") or self.free:
            Q = r.uniform(-np.pi, np.pi, (B, nq))
            V = r.normal(size=(B, d)) * 1.5
        else:
            c = min(m, nq)
            Q[:, -c:] += r.uniform(-.1, .1, (B, c))
            V = .5 * r.normal(size=(B, d))
        hold = r.integers(3, 9, B)
        seg = np.arange(H)[None] // hold[:, None]
        U = r.uniform(self.cr[:, 0], self.cr[:, 1], (B, H, m))
        U = np.take_along_axis(U, seg[..., None], 1)
        q, v = self.roll(self.m0, Q, V, U)
        q = np.concatenate([Q[:, None], q[:, :-1]], 1).reshape(-1, nq)
        v = np.concatenate([V[:, None], v[:, :-1]], 1).reshape(-1, d)
        U = U.reshape(-1, m)
        ok = np.flatnonzero(np.isfinite(q).all(1) & np.isfinite(v).all(1) & (np.abs(v).max(1) < 60))
        i = r.permutation(ok)[:n]
        while len(i) < n:
            i = np.concatenate([i, r.choice(ok, n - len(i))])
        return q[i], v[i], U[i]

    def feats(self, Q, V):
        m0 = self.m0
        out = []
        for j in range(m0.njnt):
            t, a = m0.jnt_type[j], m0.jnt_qposadr[j]
            if t == 0:
                w, x, y, z = np.moveaxis(Q[..., a + 3:a + 7], -1, 0)
                out += [Q[..., a + 2], 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y),
                        2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
            elif t == 3:
                out += [np.sin(Q[..., a]), np.cos(Q[..., a])]
            elif t == 2:
                out += [Q[..., a]]
        return np.concatenate([np.stack(out, -1), V], -1)

    def record(self) -> dict:
        mj = self._mj
        return dict(system=self.name, simulator="mujoco", mujoco=mj.__version__, asset=self.asset[0],
                    asset_sha256=self.asset[1], integrator=int(self.m0.opt.integrator),
                    integrator_name=mj.mjtIntegrator(self.m0.opt.integrator).name, timestep=self.dt,
                    frame_skip=1, disableflags=int(self.m0.opt.disableflags), enableflags=int(self.m0.opt.enableflags),
                    params=self.params, nq=self.nq, nv=self.nv, nu=self.nu)
