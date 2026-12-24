"""Controllers. Each returns a chart velocity v (gain lambda = 1 throughout).

whvs     : rho=rho1 until the straight radial path from the current pose estimate to the goal keeps
           every feature at margin >= mu (checked at 41 scalings), then rho=0 until ||x|| <= 0.06,
           then rho=25. Phases never revert. This is the state-based form of the certified
           50 -> 0 -> 25 schedule (on the ten certified starts it switches after 22-27 updates).
fixed25  : rho = 25 throughout.
ibvs     : u = -L^+ (s - s*) with depths from the pose estimate (classical IBVS).
pbvs     : v = -x (rho = 0).
2.5d     : task e = (s_ref - s_ref*, log(Z_ref/Z_ref*), r), v = -(De)^{-1} e (Malis et al. 1999,
           with the pose known; reference point = landmark closest to the image centre at the goal).
switch   : switched IBVS/PBVS in the spirit of Gans & Hutchinson (2007): start with PBVS; switch to
           IBVS when ||e|| exceeds gamma times its value at the last switch, and back to PBVS when
           ||x|| exceeds gamma times its value at the last switch (gamma = 1.25, minimum dwell 1 update).
qp       : buffered CLF-CBF QP of the manuscript (margin buffer 0.001), solved with SLSQP.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, LinearConstraint
import sim

NAMES = ['whvs', 'fixed25', 'ibvs', 'pbvs', '2.5d', 'switch', 'qp']


def radial_ok(x, P, mu, n=41):
    for a in np.linspace(0, 1, n):
        s, p = sim.project(a * x, P)
        if p[:, 2].min() <= 0 or sim.margin(s) < mu:
            return False
    return True


class Controller:
    def __init__(self, name, P, rho1=50., mu=0.002, gamma=1.25, weights=None, qbuf=0.001):
        self.name, self.P, self.rho1, self.mu, self.gamma = name, P, rho1, mu, gamma
        self.weights = weights; self.k = 0; self.qbuf = qbuf
        self.sd, pd = sim.project(np.zeros(6), P)
        self.ref = int(np.argmin(np.linalg.norm(self.sd.reshape(-1, 2), axis=1)))
        self.zref = pd[self.ref, 2]
        self.phase = 1; self.phase1_updates = 0
        self.mode = 'pbvs'; self.anchor = None; self.dwell = 0; self.switches = 0

    def __call__(self, x, s):
        P = self.P
        _, p = sim.project(x, P)
        n = self.name
        if n == 'sched':   # a certified weight sequence, then rho=25
            w = self.weights[self.k] if self.k < len(self.weights) else 25.
            self.k += 1
            return sim.hybrid(x, s, p, P, self.sd, w)
        if n == 'whvs':
            if self.phase == 1 and radial_ok(x, P, self.mu):
                self.phase = 2
            if self.phase == 2 and np.linalg.norm(x) <= 0.06:
                self.phase = 3
            if self.phase == 1:
                self.phase1_updates += 1
            rho = {1: self.rho1, 2: 0., 3: 25.}[self.phase]
            return sim.hybrid(x, s, p, P, self.sd, rho)
        if n == 'fixed25':
            return sim.hybrid(x, s, p, P, self.sd, 25.)
        if n == 'pbvs':
            return -x
        if n == 'ibvs':
            L = sim.interaction(s, p)
            return sim.Pmap(x) @ (-np.linalg.pinv(L) @ (s - self.sd))
        if n == '2.5d':
            def task(y):
                sy, py = sim.project(y, P)
                i = self.ref
                return np.r_[sy[2 * i:2 * i + 2] - self.sd[2 * i:2 * i + 2],
                             np.log(py[i, 2] / self.zref), y[3:]]
            e = task(x)
            D = np.column_stack([(task(x + 1e-6 * E) - task(x - 1e-6 * E)) / 2e-6 for E in np.eye(6)])
            return -np.linalg.solve(D, e)
        if n == 'switch':
            e = np.linalg.norm(s - self.sd); px = np.linalg.norm(x)
            if self.anchor is None:
                self.anchor = (e, px)
            self.dwell += 1
            if self.dwell > 1:
                if self.mode == 'pbvs' and e > self.gamma * self.anchor[0]:
                    self.mode, self.anchor, self.dwell = 'ibvs', (e, px), 0; self.switches += 1
                elif self.mode == 'ibvs' and px > self.gamma * self.anchor[1]:
                    self.mode, self.anchor, self.dwell = 'pbvs', (e, px), 0; self.switches += 1
            if self.mode == 'pbvs':
                return -x
            L = sim.interaction(s, p)
            return sim.Pmap(x) @ (-np.linalg.pinv(L) @ (s - self.sd))
        if n == 'qp':
            return qp(x, s, p, P, buffer=self.qbuf)
        raise ValueError(n)


def qp(x, s, p, P, buffer=0.001):
    """Buffered CLF-CBF QP of the manuscript (copied from benchmark/compare.py)."""
    j = sim.interaction(s, p) @ np.linalg.inv(sim.Pmap(x))
    h = np.tile(sim.FOV, len(s) // 2) - buffer
    v0 = -x
    C = np.vstack((np.column_stack((-j, np.zeros(len(s)))), np.column_stack((j, np.zeros(len(s)))),
                   np.r_[-x, 1.], np.r_[np.zeros(6), 1.]))
    lim = np.r_[-5 * (h - s), -5 * (h + s), .2 * (x @ x), 0.]
    if np.min(C @ np.r_[v0, 0.] - lim) >= 0:
        return v0
    ref = np.r_[v0, 0.]; scale = np.r_[np.ones(6), 100.]
    q = minimize(lambda u: .5 * np.sum(scale * (u - ref)**2), ref, jac=lambda u: scale * (u - ref),
                 constraints=[LinearConstraint(C, lim, np.inf)], method='SLSQP',
                 options={'maxiter': 100, 'ftol': 1e-11})
    return q.x[:6] if q.success and np.min(C @ q.x - lim) > -1e-8 else None
