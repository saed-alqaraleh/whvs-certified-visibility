"""Representative runs with full traces (SIMULATION ONLY)."""
import json, sys
from pathlib import Path
from runner2 import run
import extra
extra.B = Path(sys.argv[1]); O = Path('out')
C = {(s['geom'], s['idx']): s for s in extra.cert_jobs()}
res = {}
for geom, idx in (('case1', 9), ('planar', 0)):
    s = C[(geom, idx)]
    for m in ['sched', 'fixed25', 'ibvs', 'pbvs', '2.5d', 'switch', 'qp']:
        for mode in ('exact', 'realistic'):
            kw = dict(noisy=(mode == 'realistic'), horizon=12.0, trace=True, seed=7)
            if m == 'sched': kw['weights'] = s['weights']
            if m == 'qp': kw['qbuf'] = 0.005
            res[f'{geom}|{idx}|{m}|{mode}'] = run(s['x'], geom, m, **kw)
            r = res[f'{geom}|{idx}|{m}|{mode}']; print(geom, m, mode, r['outcome'], round(r['min_margin'] * 800, 2), round(r['path_m'], 2))
(O / 'traces.json').write_text(json.dumps(res))
