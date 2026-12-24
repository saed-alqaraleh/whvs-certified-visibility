import json, sys
from multiprocessing import Pool
from pathlib import Path
from runner import run
import extra
O=Path('out'); extra.B=Path(sys.argv[1])
def job(a):
    s,kw=a; r=run(s['x'],s['geom'],'qp',**kw); return dict(geom=s['geom'],idx=s['idx'],bin=s.get('bin','certified'),kw=kw,**r)
if __name__=='__main__':
    C=extra.cert_jobs(); R=json.loads((O/'random_starts.json').read_text())['starts']
    J=[(s,dict(qbuf=b,execution='twist',noisy=True,seed=1000+s['idx'],horizon=12.0)) for s in C+R for b in (0.005,)]
    J+=[(s,dict(qbuf=0.005)) for s in C+R]
    with Pool(2) as p: res=p.map(job,J,chunksize=2)
    (O/'qpbuf.json').write_text(json.dumps(res)); print(len(res))
