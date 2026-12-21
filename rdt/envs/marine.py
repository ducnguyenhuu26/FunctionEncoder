"""BlueROV2 (heavy configuration): 6-DOF Fossen model with published parameters.

Source of every number: von Benzon, Sorensen, Uth, Ouyang, Lyngdoh, Ge and Liniger,
"An Open-Source Benchmark Simulator: Control of a BlueROV2 Underwater Robot",
J. Mar. Sci. Eng. 10(12):1898, 2022, Table A1 (mass, volume, inertia, centre of buoyancy,
damping, added mass), Figure A4 (thruster allocation matrix of the heavy configuration and
the +-30 N thruster limit). Model: Fossen's equations as in their Eqs. (1)-(12),

    M nu_dot + C(nu) nu + D(nu) nu + g(eta) = tau,   M = M_RB + M_A,   eta_dot = J(eta) nu,

with the centre of gravity at the body origin (their Assumption 4) and diagonal added mass
and damping (their Eqs. (7), (10), (11)).

Simplifications, all stated in the paper's appendix of systems:
* the control is the vector of eight thruster forces, normalised to [-1, 1] (x 30 N); the
  voltage-to-force polynomial (their Eq. 18) and the third-order thruster lag (Eq. 19) are
  left out, so the system is control-affine as the method requires;
* no ocean current and no tether (their Sections 5 and 6 are optional add-ons);
* Euler angles (ZYX) for attitude; sampled pitch stays well away from +-pi/2.

Edits (inertia-type factors first). Every edit multiplies the named parameters by 1+lam:
    mass_only    rigid-body mass m (translational M_RB, C_RB and the weight W = m g)
    inertia_only rigid-body inertia diag(Ix, Iy, Iz) (rotational M_RB and C_RB)
    added_mass   all six added-mass coefficients (M_A and C_A)
    damping      all linear and quadratic damping coefficients
    gear         thruster force scale (allocation matrix)
Each edit enters M or the right-hand side affinely, so combined edits obey the joint law.
"""
from __future__ import annotations

import numpy as np

S_, C_ = np.sin, np.cos

# Table A1 (von Benzon et al., 2022)
G, RHO = 9.82, 1000.0
MASS, VOLUME = 13.5, 0.0134
INERTIA = np.array([0.26, 0.23, 0.37])
ZB = -0.01                                     # centre of buoyancy (0, 0, -0.01) m
D_LIN = np.array([13.7, 0.0, 33.0, 0.0, 0.8, 0.0])         # Xu Yv Zw Kp Mq Nr
D_QUAD = np.array([141.0, 217.0, 190.0, 1.19, 0.47, 1.5])  # Xu|u| ... Nr|r|
ADDED = np.array([6.36, 7.12, 18.68, 0.189, 0.135, 0.222])  # X_udot ... N_rdot
# Figure A4: thruster allocation matrix (rows surge sway heave roll pitch yaw), +-30 N
TAM = np.array([
    [0.7071, 0.7071, -0.7071, -0.7071, 0, 0, 0, 0],
    [-0.7071, 0.7071, -0.7071, 0.7071, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, 1, 1, -1],
    [0, 0, 0, 0, 0.218, 0.218, -0.218, -0.218],
    [0, 0, 0, 0, 0.12, -0.12, 0.12, -0.12],
    [-0.1888, 0.1888, 0.1888, -0.1888, 0, 0, 0, 0],
])
F_MAX = 30.0
# Table 4: maximum velocities (used only to scale the sampled reference states)
V_MAX = np.array([0.72, 0.63, 0.71, 5.2, 4.9, 3.6])

FACTORS = ["mass_only", "inertia_only", "added_mass", "damping", "gear"]


def skew(a):
    """S(a) b = a x b, batched over the leading axis."""
    z = np.zeros(a.shape[:-1])
    x, y, w = a[..., 0], a[..., 1], a[..., 2]
    return np.stack([np.stack([z, -w, y], -1), np.stack([w, z, -x], -1), np.stack([-y, x, z], -1)], -2)


def parts(p):
    """Physical parameters of the edited vehicle for multipliers p = 1 + lam."""
    m = MASS * p[0]
    I = INERTIA * p[1]
    A = ADDED * p[2]
    Dl, Dq = D_LIN * p[3], D_QUAD * p[3]
    B = TAM * F_MAX * p[4]
    return m, I, A, Dl, Dq, B


def mass_matrix(p):
    m, I, A, *_ = parts(p)
    return np.diag(np.concatenate([np.full(3, m), I]) + A)


def bluerov2(q, v, u, p):
    """nu_dot = M^-1 (tau - C(nu) nu - D(nu) nu - g(eta)). q = eta (n-frame), v = nu (b-frame)."""
    m, I, A, Dl, Dq, B = parts(p)
    n = len(v)
    v1, v2 = v[:, :3], v[:, 3:]
    # Coriolis (Fossen 2011, Eqs. 3.57 and 6.43 with r_g = 0 and diagonal added mass)
    c_rb = np.concatenate([np.cross(v2, m * v1), np.cross(v2, I * v2)], 1)
    a1, a2 = A[:3] * v1, A[3:] * v2
    c_a = np.concatenate([np.cross(v2, a1), np.cross(v1, a1) + np.cross(v2, a2)], 1)
    damp = (Dl + Dq * np.abs(v)) * v
    # restoring forces (their Eq. 12), r_g = 0, r_b = (0, 0, ZB)
    W, Bf = m * G, RHO * G * VOLUME
    phi, th = q[:, 3], q[:, 4]
    g = np.stack([(W - Bf) * S_(th), -(W - Bf) * C_(th) * S_(phi), -(W - Bf) * C_(th) * C_(phi),
                  -ZB * Bf * C_(th) * S_(phi), -ZB * Bf * S_(th), np.zeros(n)], 1)
    tau = u @ B.T
    Minv = 1.0 / (np.concatenate([np.full(3, m), I]) + A)
    return (tau - c_rb - c_a - damp - g) * Minv


def jac(q):
    """J(eta) with ZYX Euler angles: eta_dot = J nu (Fossen 2011, Eq. 2.40)."""
    phi, th, psi = q[:, 3], q[:, 4], q[:, 5]
    cf, sf, ct, st, cp, sp = C_(phi), S_(phi), C_(th), S_(th), C_(psi), S_(psi)
    n = len(q)
    J = np.zeros((n, 6, 6))
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = cp * ct, -sp * cf + cp * st * sf, sp * sf + cp * cf * st
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = sp * ct, cp * cf + sf * st * sp, -cp * sf + st * sp * cf
    J[:, 2, 0], J[:, 2, 1], J[:, 2, 2] = -st, ct * sf, ct * cf
    J[:, 3, 3], J[:, 3, 4], J[:, 3, 5] = 1, sf * st / ct, cf * st / ct
    J[:, 4, 4], J[:, 4, 5] = cf, -sf
    J[:, 5, 4], J[:, 5, 5] = sf / ct, cf / ct
    return J


class BlueROV2:
    """Same interface as ext.Ext. Output is the declared derivative nu_dot, which equals the
    one-step change (nu+ - nu)/dt of the semi-implicit Euler step used for rollouts."""
    is_mujoco = False
    free = True
    dt = 0.01

    def __init__(self, name="BlueROV2"):
        self.name = self.base = name
        self.params = list(FACTORS)
        self.nq = self.nv = 6
        self.nu = TAM.shape[1]
        self.k, self.d, self.m = len(self.params), self.nv, self.nu
        self.cr = np.tile([[-1., 1.]], (self.nu, 1))

    def feats(self, Q, V):
        a = Q[..., 3:5]
        return np.concatenate([S_(a), C_(a), V], -1)

    def f(self, Q, V, U, lam):
        return bluerov2(np.asarray(Q, float), np.asarray(V, float), np.asarray(U, float), 1 + np.asarray(lam, float))

    def sample(self, r, n):
        Q = np.zeros((n, 6))
        Q[:, 3:5] = r.uniform(-0.6, 0.6, (n, 2))
        Q[:, 5] = r.uniform(-np.pi, np.pi, n)
        V = r.normal(size=(n, 6)) * 0.5 * V_MAX
        U = r.uniform(-1, 1, (n, self.nu))
        return Q, V, U

    def step(self, Q, V, U, lam):
        Vn = V + self.dt * self.f(Q, V, U, lam)
        return self.integrate(Q, Vn), Vn

    def integrate(self, Q, Vn):
        return Q + self.dt * np.einsum("bij,bj->bi", jac(Q), Vn)

    def record(self):
        return dict(system=self.name, simulator="ode", output="declared derivative", params=self.params,
                    nq=self.nq, nv=self.nv, nu=self.nu, domain="marine robotics",
                    source="von Benzon et al. 2022, JMSE 10:1898, Table A1 and Fig. A4")
