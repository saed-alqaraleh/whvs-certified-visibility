"""Extended closed-loop runner (SIMULATION ONLY): traces, noise level, latency, calibration errors.

sigma_px   : image noise std (pixels at F_PX)
latency    : command delay in updates (0, 1, 2, ...)
focal_err  : relative focal-length error of the assumed intrinsics (measured s is scaled by 1/(1+focal_err))
model_err  : std (m) of the error in every landmark coordinate of the controller's target model
The controller, its desired features and the pose estimator all use the (possibly wrong) model;
visibility and success are judged on the true geometry.
"""
import numpy as np
import sim
from controllers import Controller


def run(x0, geom, method, T=0.02, horizon=12.0, execution='twist', noisy=True, seed=0,
        sigma_px=0.5, latency=1, focal_err=0.0, model_err=0.0, mu=0.005, qbuf=0.005,
        rho1=50., sub=10, trace=False, weights=None, success_tol=0.01):
    P = sim.GEOMS[geom]
    rng = np.random.default_rng(seed)
    Pm = P + (rng.normal(0, model_err, P.shape) if model_err else 0.0)
    ctl = Controller(method, Pm, rho1=rho1, mu=mu, weights=weights, qbuf=qbuf)
    x = np.array(x0, float); xhat = x.copy()
    queue = [np.zeros(6)] * latency
    path = 0.0; mmin = np.inf; t_1cm = None; out = 'timeout'
    tr = dict(t=[], x=[], xhat=[], s=[], v=[], u=[], rho=[], margin=[]) if trace else None
    n = int(round(horizon / T))
    for k in range(n):
        nx = np.linalg.norm(x)
        if t_1cm is None and nx < 0.01:
            t_1cm = k * T
        if not noisy and nx < 1e-4:
            out = 'goal'; break
        s, p = sim.project(x, P)
        if noisy:
            sm = s / (1 + focal_err) + rng.normal(0, sigma_px / sim.F_PX, s.shape)
            xhat = sim.pnp(sm, xhat, Pm)
            v_new = ctl(xhat, sm)
        else:
            sm = s; v_new = ctl(x, s)
        if v_new is None:
            out = 'solver_failure'; break
        queue.append(v_new); v = queue.pop(0)
        u = np.linalg.solve(sim.Pmap(x), v)
        if trace:
            rho = {1: rho1, 2: 0., 3: 25.}.get(ctl.phase) if method == 'whvs' else None
            if method == 'sched':
                rho = weights[ctl.k - 1] if ctl.k - 1 < len(weights) else 25.
            tr['t'].append(k * T); tr['x'].append(x.tolist()); tr['xhat'].append(xhat.tolist())
            tr['s'].append(s.tolist()); tr['v'].append(v.tolist()); tr['u'].append(u.tolist())
            tr['rho'].append(rho); tr['margin'].append(sim.margin(s))
        bad = False; prev = x
        for i in range(1, sub + 1):
            z = sim.twist_step(x, u, T * i / sub) if execution == 'twist' else x + T * i / sub * v
            sz, pz = sim.project(z, P)
            m = sim.margin(sz); mmin = min(mmin, m)
            path += np.linalg.norm(z[:3] - prev[:3]); prev = z
            if m <= 0 or pz[:, 2].min() <= 0 or np.linalg.norm(z[3:]) >= np.pi:
                bad = True; break
        if bad:
            out = 'visibility_loss'
            if trace:
                tr['t'].append((k + i / sub) * T); tr['x'].append(z.tolist()); tr['xhat'].append(xhat.tolist())
                tr['s'].append(sz.tolist()); tr['v'].append(v.tolist()); tr['u'].append(u.tolist())
                tr['rho'].append(tr['rho'][-1]); tr['margin'].append(m)
            break
        x = z
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 50:
            out = 'divergence'; break
    final = float(np.linalg.norm(x))
    if out == 'timeout':
        out = 'goal' if (final < success_tol if noisy else final < 1e-3) else 'no_convergence'
    res = dict(outcome=out, t_1cm=t_1cm, min_margin=float(mmin), path_m=float(path), final_norm=final,
               final_t_mm=float(np.linalg.norm(x[:3]) * 1e3), final_r_deg=float(np.degrees(np.linalg.norm(x[3:]))))
    if trace:
        res['trace'] = tr
    return res
