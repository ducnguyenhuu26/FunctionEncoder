"""New systems (spec review-4 candidates): interface, physics checks and the joint law.

The joint law is checked on exact simulator outputs only (no model): for systems whose
edits enter the mass matrix and the right-hand side affinely,
    M(lam) f(lam) - M0 f0 = sum_j [M(lam_j e_j) f(lam_j e_j) - M0 f0].
"""
import numpy as np
import pytest

from rdt.envs import make_env
from rdt.envs import marine


def _rho(env, Q, V, U, lam):
    """Interaction size ||f_lam - sum of exact singles|| / ||f_lam - f0|| (ground truth only)."""
    f0 = env.f(Q, V, U, np.zeros(env.k))
    fl = env.f(Q, V, U, lam)
    s = f0.copy()
    for j in np.flatnonzero(lam):
        e = np.zeros(env.k)
        e[j] = lam[j]
        s += env.f(Q, V, U, e) - f0
    return np.linalg.norm(fl - s) / np.linalg.norm(fl - f0)


def test_bluerov2_interface_and_finite():
    env = make_env("BlueROV2")
    assert env.params == ["mass_only", "inertia_only", "added_mass", "damping", "gear"]
    Q, V, U = env.sample(np.random.default_rng(0), 256)
    assert Q.shape == (256, 6) and V.shape == (256, 6) and U.shape == (256, 8)
    f = env.f(Q, V, U, np.zeros(env.k))
    assert f.shape == (256, 6) and np.isfinite(f).all()
    q1, v1 = env.step(Q, V, U, np.zeros(env.k))
    assert np.allclose((v1 - V) / env.dt, f)
    assert env.feats(Q, V).shape == (256, 10)


def test_bluerov2_physics():
    env = make_env("BlueROV2")
    z = np.zeros((1, 6))
    # at rest, level: net weight minus buoyancy (13.5*9.82 - 1000*9.82*0.0134) pushes down (+z)
    f = env.f(z, z, np.zeros((1, 8)), np.zeros(env.k))
    W, B = marine.MASS * marine.G, marine.RHO * marine.G * marine.VOLUME
    assert np.isclose(f[0, 2], (W - B) / (marine.MASS + marine.ADDED[2]))
    assert np.allclose(f[0, [0, 1, 3, 4, 5]], 0)
    # rolled vehicle: buoyancy above the centre of gravity rights it
    q = z.copy(); q[0, 3] = 0.3
    assert env.f(q, z, np.zeros((1, 8)), np.zeros(env.k))[0, 3] < 0
    # all four horizontal thrusters forward-positive pattern gives pure surge
    u = np.array([[1, 1, -1, -1, 0, 0, 0, 0]], float)
    f = env.f(z, z, u, np.zeros(env.k)) - env.f(z, z, 0 * u, np.zeros(env.k))
    assert f[0, 0] > 0 and np.allclose(f[0, 1:], 0, atol=1e-12)
    # gear doubles the thrust contribution
    lam = np.zeros(env.k); lam[4] = 1.0
    g2 = env.f(z, z, u, lam) - env.f(z, z, 0 * u, lam)
    assert np.allclose(g2, 2 * f)


def test_bluerov2_joint_law_and_interaction():
    env = make_env("BlueROV2")
    Q, V, U = env.sample(np.random.default_rng(1), 512)
    lam = np.array([0.4, -0.4, 0.75, 0.4, -0.6])
    M = lambda l: np.diag(marine.mass_matrix(1 + l))
    f0 = env.f(Q, V, U, np.zeros(env.k))
    lhs = M(lam) * env.f(Q, V, U, lam) - M(np.zeros(env.k)) * f0
    rhs = 0
    for j in range(env.k):
        e = np.zeros(env.k); e[j] = lam[j]
        rhs = rhs + M(e) * env.f(Q, V, U, e) - M(np.zeros(env.k)) * f0
    assert np.allclose(lhs, rhs, atol=1e-9)
    # non-additive: the sum of exact single changes misses a visible share of the joint change
    assert _rho(env, Q, V, U, lam) > 0.05


def _meff(env, lam, Q):
    """Implicitfast effective mass M(q) + dt diag(damping) of the edited model, per sample."""
    import mujoco
    m = env.model(1 + np.asarray(lam, float))
    d = mujoco.MjData(m)
    out = np.empty((len(Q), env.nv, env.nv))
    for i, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        mujoco.mj_fullM(m, out[i], d.qM)
        out[i] += env.dt * np.diag(m.dof_damping)
    return out


@pytest.mark.parametrize("name,n_u", [("Panda7", 7), ("TriFinger", 9), ("Crazyflie", 4)])
def test_mujoco_new_interface(name, n_u):
    env = make_env(name)
    Q, V, U = env.sample(np.random.default_rng(0), 128)
    assert U.shape == (128, n_u) and env.nu == n_u
    f = env.f(Q, V, U, np.zeros(env.k))
    assert f.shape == (128, env.nv) and np.isfinite(f).all()
    assert env.record()["asset_sha256"] == env.asset[1]


@pytest.mark.parametrize("name", ["Panda7", "TriFinger"])
def test_mujoco_new_joint_law(name):
    env = make_env(name)
    Q, V, U = env.sample(np.random.default_rng(2), 64)
    lam = np.array([0.4, -0.4, 0.75, 0.4])
    z = np.zeros(env.k)
    mv = lambda l: np.einsum("bij,bj->bi", _meff(env, l, Q), env.f(Q, V, U, l))
    lhs = mv(lam) - mv(z)
    rhs = sum(mv(np.eye(env.k)[j] * lam[j]) - mv(z) for j in range(env.k))
    assert np.abs(lhs - rhs).max() <= 1e-8 * np.abs(lhs).max()
    assert _rho(env, Q, V, U, lam) > 0.05


def test_trifinger_kinematics_and_limits():
    import mujoco
    env = make_env("TriFinger")
    m = env.m0
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # zero configuration: each fingertip hangs 0.32 m below the holder (z = 0.29), as in the URDF
    for s in ("0", "120", "240"):
        assert np.isclose(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tip_" + s)][2], -0.03)
    assert np.allclose(m.actuator_gear[:, 0], 0.36)
    # three fingers of 0.26689 + 0.27163 + 0.05569 + 0.0092 kg plus the 20 g payload
    assert np.isclose(m.body_mass.sum(), 3 * 0.60341 + 0.02)
