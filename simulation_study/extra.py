"""Follow-up experiments: certified weight sequences under a twist hold; radial-check margin; visible-only perturbations."""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import sim
from runner import run
B = Path(sys.argv[1]) if len(sys.argv) > 1 else None; O = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")

def cert_jobs():
    J = []
    for i in range(10):
        c = json.loads((B / f'certificate_{i}.json').read_text())['route']
        w = [50.] * c['initial_ratio_50_updates'] + [0.] * c['updates_at_ratio_zero']
        J.append(dict(geom='case1', idx=i, x=c['start'], weights=w))
    for i in range(4):
        d = json.loads((B / f'planar/certificate_{i}_35.json').read_text())
        w = [(float(l) + float(h)) / 2 for l, h in d['schedule']] + [0.] * d['radial_updates']
        J.append(dict(geom='planar', idx=i, x=d['start'], weights=w))
    return J

def job(a):
    st, method, kw = a
    r = run(st['x'], st['geom'], method, **kw)
    return dict(geom=st['geom'], idx=st['idx'], bin=st.get('bin', 'certified'), method=method,
                kw={k: v for k, v in kw.items() if k != 'weights'}, **r)

if __name__ == '__main__':
    C = cert_jobs()
    R = json.loads((O / 'random_starts.json').read_text())['starts']
    J = []
    for s in C:
        for ex in ('chart', 'twist'):
            J.append((s, 'sched', dict(execution=ex, weights=s['weights'])))
        J.append((s, 'sched', dict(execution='twist', noisy=True, seed=2000 + s['idx'], horizon=12.0, weights=s['weights'])))
    for s in C + R:
        for mu in (0.005, 0.01):
            J.append((s, 'whvs', dict(execution='twist', mu=mu)))
            J.append((s, 'whvs', dict(execution='twist', mu=mu, noisy=True, seed=1000 + s['idx'], horizon=12.0)))
    rng = np.random.default_rng(7)
    for s in C:
        P = sim.GEOMS[s['geom']]
        for h in (1e-4, 1e-3, 1e-2, 5e-2):
            n = 0; draws = 0
            while n < 20:
                draws += 1
                x = np.array(s['x']) + rng.uniform(-h, h, 6)
                sx, px = sim.project(x, P)
                if px[:, 2].min() > 0 and sim.margin(sx) > 0:
                    J.append((dict(geom=s['geom'], idx=s['idx'], bin=f'h={h}', x=x.tolist()), 'whvs', {})); n += 1
    with Pool(2) as pool:
        res = pool.map(job, J, chunksize=2)
    (O / 'extra.json').write_text(json.dumps(res)); print(len(res))
