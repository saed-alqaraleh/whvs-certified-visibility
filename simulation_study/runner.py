"""One closed-loop run. SIMULATION ONLY."""
import numpy as np
import sim
from controllers import Controller

SIGMA_PX = 0.5


def run(x0, geom, method, T=0.02, horizon=18.0, execution='chart', noisy=False, seed=0,
        rho1=50., sub=10, goal=1e-4, mu=0.002, weights=None, qbuf=0.001):
    P = sim.GEOMS[geom]
    rng = np.random.default_rng(seed)
    ctl = Controller(method, P, rho1=rho1, mu=mu, weights=weights, qbuf=qbuf)
    x = np.array(x0, float)
    xhat = x.copy(); pending = np.zeros(6)
    path = 0.0; mmin = np.inf; t_goal = None; t_1cm = None
    out = 'timeout'
    n = int(round(horizon / T))
    for k in range(n):
        nx = np.linalg.norm(x)
        if t_1cm is None and nx < 0.01:
            t_1cm = k * T
        if not noisy and nx < goal:
            out, t_goal = 'goal', k * T; break
        s, p = sim.project(x, P)
        if noisy:
            sm = s + rng.normal(0, SIGMA_PX / sim.F_PX, s.shape)
            xhat = sim.pnp(sm, xhat, P)
            v_new = ctl(xhat, sm)
        else:
            v_new = ctl(x, s)
        if v_new is None:
            out = 'solver_failure'; break
        if noisy:                       # one-update latency
            v, pending = pending, v_new
        else:
            v = v_new
        u = np.linalg.solve(sim.Pmap(x), v) if execution == 'twist' else None
        bad = False; prev = x
        for i in range(1, sub + 1):
            z = sim.twist_step(x, u, T * i / sub) if execution == 'twist' else x + T * i / sub * v
            sz, pz = sim.project(z, P)
            m = sim.margin(sz)
            mmin = min(mmin, m)
            path += np.linalg.norm(z[:3] - prev[:3]); prev = z
            if m <= 0 or pz[:, 2].min() <= 0 or np.linalg.norm(z[3:]) >= np.pi:
                bad = True; break
        if bad:
            out = 'visibility_loss'; break
        x = z
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 50:
            out = 'divergence'; break
    final = float(np.linalg.norm(x))
    if noisy and out == 'timeout':
        out = 'goal' if final < 5e-3 else 'no_convergence'
    if not noisy and out == 'timeout' and final < 1e-3:
        out = 'slow'
    return dict(outcome=out, t_goal=t_goal, t_1cm=t_1cm, min_margin=float(mmin),
                path_m=float(path), final_norm=final,
                phase1=ctl.phase1_updates if method == 'whvs' else None,
                switches=ctl.switches if method == 'switch' else None)
