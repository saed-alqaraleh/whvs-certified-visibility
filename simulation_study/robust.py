"""Robustness sweeps (SIMULATION ONLY): noise level, latency, focal-length error, target-model error."""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from runner2 import run
import extra
extra.B = Path(sys.argv[1]); O = Path('out')
METHODS = ['whvs', 'qp', 'fixed25', '2.5d']
CONDS = ([dict(sigma_px=s) for s in (0.0, 0.5, 1.0, 2.0, 3.0)] +
         [dict(latency=l) for l in (0, 2, 3)] +
         [dict(focal_err=f) for f in (-0.10, -0.05, 0.05, 0.10)] +
         [dict(model_err=e) for e in (0.002, 0.005)])

def job(a):
    s, m, c = a
    kw = dict(c)
    if m == 'sched': kw['weights'] = s['weights']
    r = run(s['x'], s['geom'], m, seed=3000 + s['idx'], **kw)
    return dict(geom=s['geom'], idx=s['idx'], bin=s.get('bin', 'certified'), method=m, cond=c, **r)

if __name__ == '__main__':
    C = extra.cert_jobs()
    R = json.loads((O / 'random_starts.json').read_text())['starts']
    Rs = [s for s in R if s['idx'] < 5]          # 5 per margin bin per geometry = 30 starts
    J = [(s, m, c) for c in CONDS for s in C + Rs for m in METHODS]
    J += [(s, 'sched', c) for c in CONDS for s in C]
    with Pool(2) as p:
        res = p.map(job, J, chunksize=2)
    (O / 'robust.json').write_text(json.dumps(res)); print(len(res))
