"""Simulation testbed for the WHVS manuscript (SIMULATION ONLY, no hardware).

Pose chart x = (C, r): camera centre C (m, desired frame) and rotation vector r of R,
which maps current-camera coordinates into the desired frame. Features s_i = p_xy/p_z with
p_i = R^T (Q_i - C). Image half-widths FOV = (0.8, 0.7) normalized.

Execution models
  'chart' : the chart velocity v is held over each update (the model certified in the paper)
  'twist' : the camera twist u = P(x)^{-1} v (camera frame) is held; motion integrated exactly on SE(3)
Sensing models
  exact  : the controller sees the true pose and features
  noisy  : features + Gaussian pixel noise, pose from Gauss-Newton PnP, one-update command latency
"""
import numpy as np
from scipy.spatial.transform import Rotation

FOV = np.array([0.8, 0.7])
F_PX = 800.0          # illustrative focal length for pixel conversions
CASE1 = (np.array([[0., 0., 0.], [1., 0., 0.], [.62, .38, 0.], [.31, .88, .31]])
         - np.array([-.66, -.43, 2.49])) @ np.diag([1., -1., -1.])
PLANAR = np.array([[-.55, -.40, 2.40], [.55, -.40, 2.40], [.55, .40, 2.40], [-.55, .40, 2.40]])
GEOMS = {'case1': CASE1, 'planar': PLANAR}


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def jl(r):
    t = np.linalg.norm(r); S = skew(r)
    if t < 1e-5:
        return np.eye(3) + (0.5 - t * t / 24) * S + (1 / 6 - t * t / 120) * (S @ S)
    return np.eye(3) + (1 - np.cos(t)) / t**2 * S + (t - np.sin(t)) / t**3 * (S @ S)


def rot(r):
    return Rotation.from_rotvec(r).as_matrix()


def project(x, P):
    p = (P - x[:3]) @ rot(x[3:])
    return (p[:, :2] / p[:, 2:3]).ravel(), p


def margin(s):
    return float(np.min(FOV - np.abs(s.reshape(-1, 2))))


def interaction(s, p):
    """Classical point interaction matrix (camera twist u=(v,w) in camera frame)."""
    L = []
    for (u, w), z in zip(s.reshape(-1, 2), p[:, 2]):
        L.append([-1 / z, 0, u / z, u * w, -(1 + u * u), w])
        L.append([0, -1 / z, w / z, 1 + w * w, -u * w, -u])
    return np.array(L)


def Pmap(x):
    """x_dot = P(x) u for camera-frame twist u."""
    R = rot(x[3:]); M = np.zeros((6, 6))
    M[:3, :3] = R; M[3:, 3:] = np.linalg.solve(jl(x[3:]), R)
    return M


def chart_jac(x, P):
    s, p = project(x, P)
    return interaction(s, p) @ np.linalg.inv(Pmap(x))  # ds/dx = L P^{-1}


def hybrid(x, s, p, P, sd, rho):
    """v_rho = -(I + rho J^T J)^{-1} (x + rho J^T e)."""
    J = interaction(s, p) @ np.linalg.inv(Pmap(x))
    e = s - sd
    return -np.linalg.solve(np.eye(6) + rho * J.T @ J, x + rho * J.T @ e)


def twist_step(x, u, t):
    """Exact SE(3) motion under constant camera-frame twist u for time t."""
    R0 = rot(x[3:]); v, w = u[:3], u[3:]
    C = x[:3] + R0 @ (jl(t * w) @ (t * v))
    R = R0 @ rot(t * w)
    return np.r_[C, Rotation.from_matrix(R).as_rotvec()]


def chart_step(x, v, t):
    return x + t * v


def pnp(s_meas, x0, P, iters=8):
    """Gauss-Newton pose from noisy normalized features, started at x0."""
    x = x0.copy()
    for _ in range(iters):
        s, p = project(x, P)
        if p[:, 2].min() <= 0:
            return x0
        J = interaction(s, p) @ np.linalg.inv(Pmap(x))
        dx = np.linalg.lstsq(J, s_meas - s, rcond=None)[0]
        x = x + dx
        if dx @ dx < 1e-16:
            break
    if np.linalg.norm(x[3:]) >= np.pi:
        return x0
    return x
