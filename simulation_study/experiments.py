"""All revision experiments (SIMULATION ONLY). Usage: python3 experiments.py <benchmark_dir> <out_dir>"""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import sim
from runner import run
from controllers import NAMES

BENCH = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
BINS = [(0.002, 0.01), (0.01, 0.05), (0.05, 1.0)]
PER_BIN = 50


def sample_starts(geom, seed):
    rng = np.random.default_rng(seed); P = sim.GEOMS[geom]
    got = {b: [] for b in BINS}; tries = 0
    while any(len(v) < PER_BIN for v in got.values()):
        tries += 1
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        a = rng.normal(size=3); a /= np.linalg.norm(a)
        x = np.r_[d * rng.uniform(0.2, 3.0), a * np.radians(rng.uniform(0, 90))]
        s, p = sim.project(x, P)
        if p[:, 2].min() <= 0.1:
            continue
        m = sim.margin(s)
        for b in BINS:
            if b[0] <= m < b[1] and len(got[b]) < PER_BIN:
                got[b].append(x.tolist())
    return [dict(geom=geom, bin=f'{b[0]}-{b[1]}', idx=i, x=x) for b in BINS for i, x in enumerate(got[b])], tries


def certified_starts():
    out = [dict(geom='case1', idx=i, x=json.loads((BENCH / f'certificate_{i}.json').read_text())['route']['start'])
           for i in range(10)]
    out += [dict(geom='planar', idx=i, x=json.loads((BENCH / f'planar/certificate_{i}_35.json').read_text())['start'])
            for i in range(4)]
    return out


def job(a):
    st, method, kw = a
    r = run(st['x'], st['geom'], method, **kw)
    return dict(geom=st['geom'], bin=st.get('bin', 'certified'), idx=st['idx'], method=method,
                **{k: v for k, v in kw.items() if k != 'seed'}, **r)


def go(name, jobs):
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=4)
    (OUT / f'{name}.json').write_text(json.dumps(res))
    print(name, len(res), 'runs', '%.0fs' % (time.time() - t), flush=True)


if __name__ == '__main__':
    which = sys.argv[3:] or ['starts', 'baseline', 'realistic', 'sensitivity', 'perturb', 'hold']
    if 'starts' in which:
        rs = []; info = {}
        for g, seed in (('case1', 11), ('planar', 12)):
            s, tries = sample_starts(g, seed); rs += s; info[g] = tries
        (OUT / 'random_starts.json').write_text(json.dumps(dict(starts=rs, draws=info)))
    R = json.loads((OUT / 'random_starts.json').read_text())['starts']
    C = certified_starts()
    if 'baseline' in which:          # items 4 and 5: ideal model, exact state, chart hold
        go('baseline', [(s, m, {}) for s in R + C for m in NAMES])
    if 'realistic' in which:         # item 2: twist hold, pixel noise, PnP, latency
        go('realistic', [(s, m, dict(execution='twist', noisy=True, seed=1000 + s['idx'], horizon=12.0))
                         for s in R + C for m in NAMES])
    if 'sensitivity' in which:       # item 7: hold period and Phase-1 weight
        J = [(s, 'whvs', dict(T=T)) for s in R + C for T in (0.01, 0.04, 0.06)]
        J += [(s, 'qp', dict(T=T)) for s in R + C for T in (0.01, 0.04, 0.06)]
        J += [(s, 'whvs', dict(rho1=r)) for s in R + C for r in (25., 100.)]
        go('sensitivity', J)
    if 'perturb' in which:           # item 1 (empirical): perturbation boxes around certified starts
        rng = np.random.default_rng(7); J = []
        for s in C:
            for h in (1e-4, 1e-3, 1e-2, 5e-2):
                for j in range(20):
                    J.append((dict(geom=s['geom'], idx=s['idx'], bin=f'h={h}',
                                   x=(np.array(s['x']) + rng.uniform(-h, h, 6)).tolist()), 'whvs', {}))
        go('perturb', J)
    if 'hold' in which:              # chart hold vs twist hold, exact state
        go('hold', [(s, 'whvs', dict(execution='twist')) for s in C + R])
